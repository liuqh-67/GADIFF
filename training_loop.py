"""Training with deterministic validation, metric selection and resumable budgets."""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from DiffusionFreeGuidence.DiffusionCondition import GADDiffTrainer, use_bf16
from hist_field import HistDensityField
from DiffusionFreeGuidence.TrainCondition import (
    GapWindowDataset, build_model, _loc_window_m, save_checkpoint,
    calibrate_lambdas, validation_loaders, validate_completions, check_map_compatibility,
    kin_residual_quantiles, resolve_kin_floors)
from training_utils import ModelEMA, atomic_save, fixed_torch_seed
from raw_training import recover_raw_windows, RawGapWindowDataset, collate_by_length, microbatches


def train_impl(args, data, geo):
    if min(args.epoch, args.val_every, args.val_metric_every, args.val_repeats,
           args.batch_size, args.eval_batch, args.cpu_threads) < 1:
        raise ValueError('epoch, validation intervals/repeats, batches and cpu_threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    started = time.perf_counter()
    X = np.stack([data.encode(w) for w in data.train_windows])
    dt = np.array([w.dt_s for w in data.train_windows], dtype=np.float32)
    raw_stats = None
    raw_mode = getattr(args, 'train_data_mode', 'sampled') == 'raw'
    if raw_mode:
        # A comparison driver may supply an already recovered, matched subset.
        recovered = getattr(data, 'raw_train_windows', None)
        if recovered is None:
            raw_directory = args.raw_data_path or os.path.normpath(os.path.join(
                os.path.dirname(__file__), f'../data/raw/noaa/filtered/d{args.dataset_type}'))
            recovered, raw_stats = recover_raw_windows(data, raw_directory, args.test_data_path,
                                  max_sog_kn=args.raw_max_sog_kn,
                                  max_implied_kn=args.raw_max_implied_kn)
        else:
            raw_stats = getattr(data, 'raw_training_stats', None)
        windows = [recovered[i] for i in data.train_ids if i in recovered]
        if not windows:
            raise ValueError('No training windows have additional valid raw points')
        train_ds = RawGapWindowDataset(windows, data,
                        ratio_min=args.train_ratio_min, ratio_max=args.train_ratio_max,
                        jitter=args.train_gap_jitter, seed=args.seed)
        print(f'[raw] recovered={len(windows)}/{len(data.train_ids)} '
              f'points={min(map(len, train_ds.X))}..{max(map(len, train_ds.X))}; '
              f'source={(raw_stats or {}).get("source", "online_recovery")}', flush=True)
    else:
        train_ds = GapWindowDataset(X[data.train_ids], dt[data.train_ids], mode='train',
                                    ratio_min=args.train_ratio_min, ratio_max=args.train_ratio_max,
                                    jitter=args.train_gap_jitter, seed=args.seed)
    val_ds = GapWindowDataset(X[data.val_ids], dt[data.val_ids], mode='val', ratio=args.val_ratio)
    generator = torch.Generator()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=cuda, generator=generator,
                              collate_fn=collate_by_length if raw_mode else None)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch, shuffle=False, pin_memory=cuda)
    metric_loaders, val_ids = validation_loaders(args, data)
    references = {}
    loc_window = _loc_window_m(args, data)
    model = build_model(args).to(device)
    if getattr(args, 'init_from', ''):
        if args.resume:
            raise ValueError('Choose init_from or resume, not both')
        initial = torch.load(args.init_from, map_location=device, weights_only=False)
        check_map_compatibility(args, initial['cfg'], 'Fine-tuning')
        if not (np.allclose(initial['scaler_min'], data.scaler.min_) and
                np.allclose(initial['scaler_scale'], data.scaler.scale_)):
            raise ValueError('Fine-tuning requires the same training normalization')
        model.load_state_dict(initial['model'])
        del initial
    # Dead-zone scales come from the training data when kin_floor_alpha > 0
    # (same philosophy as loc_window_factor / GradNorm calibration); explicit
    # config floors act as form selectors and remain the alpha=0 fallback.
    kin_floor_auto = None
    if float(getattr(args, 'kin_floor_alpha', 0.0) or 0.0) > 0:
        quantiles = kin_residual_quantiles(
            [data.train_windows[i] for i in data.train_ids],
            quantile=float(getattr(args, 'kin_floor_quantile', 0.5)))
        kin_floor_auto = resolve_kin_floors(args, quantiles)
        print(f'[kin-floor-auto] {kin_floor_auto} (residual quantiles {quantiles})',
              flush=True)
    kin_floor_m = (kin_floor_auto or {}).get(
        'kin_floor_m', getattr(args, 'kin_floor_m', 0.0))
    kin_floor_along_m = (kin_floor_auto or {}).get(
        'kin_floor_along_m', getattr(args, 'kin_floor_along_m', 0.0))
    kin_floor_cross_m = (kin_floor_auto or {}).get(
        'kin_floor_cross_m', getattr(args, 'kin_floor_cross_m', 0.0))
    hist_field = None
    hist_weight = 0.0
    if getattr(args, 'use_hist_reg', 0) and getattr(args, 'hist_density_path', ''):
        hist_path = args.hist_density_path
        if not os.path.isabs(hist_path):
            # Same resolution rule as land_mask_path: config paths are
            # relative to the CEAJ directory regardless of the caller's cwd.
            hist_path = os.path.normpath(
                os.path.join(os.path.dirname(__file__), hist_path))
        hist_field = HistDensityField(hist_path)
        hist_weight = float(getattr(args, 'hist_weight', 0.0) or 0.0)
        print(f'[hist] density {hist_field.H}x{hist_field.W} '
              f'rho_max={float(hist_field.density.max()):.2f} '
              f'mode={"weight(w=%.2g)" % hist_weight if hist_weight > 0 else "hinge"} '
              f'from {args.hist_density_path}', flush=True)
    elif getattr(args, 'use_hist_reg', 0):
        raise ValueError('use_hist_reg=1 requires hist_density_path')
    trainer = GADDiffTrainer(model, geo, data.scaler, T=args.T,
        schedule_name=args.schedule_name, beta_1=args.beta_1, beta_T=args.beta_T,
        cosine_s=args.cosine_s, tau_m=args.tau_m, loc_window_m=loc_window,
        map_grid=args.map_grid, use_map_cond=bool(args.use_map_cond), amp=bool(args.amp),
        use_selfcond=bool(getattr(args, 'use_selfcond', 0) or 0),
        position_weight=getattr(args, 'position_weight', 1.0),
        reconstruction_weight=getattr(args, 'reconstruction_weight', 0.0),
        lambda_edge=getattr(args, 'lambda_edge', 0.0),
        curve_weight=getattr(args, 'curve_weight', 0.0),
        distill_iters=int(getattr(args, 'distill_iters', 5)),
        barrier_s=float(getattr(args, 'barrier_s', 100.0)),
        hist=hist_field, lambda_hist=0.0,
        hist_theta=float(getattr(args, 'hist_theta', 0.05)),
        hist_gate_truth=bool(getattr(args, 'hist_gate_truth', 1)),
        hist_weight=hist_weight,
        kin_floor_m=kin_floor_m,
        cog_floor_deg=getattr(args, 'cog_floor_deg', 0.0),
        kin_floor_along_m=kin_floor_along_m,
        kin_floor_cross_m=kin_floor_cross_m,
        use_kin_along=bool(getattr(args, 'use_kin_along_reg', 1)),
        use_kin_cross=bool(getattr(args, 'use_kin_cross_reg', 1))).to(device)
    ema = ModelEMA(model, args.ema_decay)
    optimizer_type = torch.optim.AdamW if args.optimizer == 'adamw' else torch.optim.Adam
    opt = optimizer_type(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=cuda)
    horizon = args.schedule_epochs or args.epoch
    if horizon < args.epoch:
        raise ValueError('schedule_epochs must be >= epoch')
    sched = (torch.optim.lr_scheduler.MultiStepLR(opt,
              milestones=[max(1, int(.75 * horizon)), max(1, int(.9 * horizon))], gamma=.1)
             if args.lr_type == 'multistep' else
             torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=horizon))
    # lambda_edge starts at 0: raw edge magnitudes early in training dwarf the
    # noise loss by orders of magnitude, so the weight comes exclusively from
    # the GradNorm calibration at calib_epoch (lambda_edge = its kappa).
    lambdas = {'geo': 0.0, 'kin': 0.0, 'cog': 0.0, 'edge': 0.0, 'hist': 0.0,
               'distill': 0.0, 'geoseg': 0.0}
    edge_on = float(getattr(args, 'lambda_edge', 0.0)) > 0
    start_epoch, best_epoch, stale = 0, -1, 0
    best_score, calibrated, history = float('inf'), False, []
    best_metrics = None
    elapsed_before = 0.0
    continuation = None
    last_path = os.path.splitext(args.model_path)[0] + '.last.pth'
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        check_map_compatibility(args, state['args'], 'Resume')
        if state['args'].get('train_data_mode', 'sampled') != getattr(args, 'train_data_mode', 'sampled'):
            raise ValueError('Cannot resume across raw/sampled training modes; use init_from for a new run')
        # Only training budget/runtime/check frequency may change on promotion.
        # 'config' is the location of the config file (like out_dir/model_path):
        # every hyperparameter it carries is compared key-by-key below, so an
        # adopted checkpoint resumed from another directory stays valid.
        ignored = {'epoch', 'resume', 'val_metric_every', 'val_every', 'early_stop_patience',
                   'min_epochs', 'device', 'num_workers', 'cpu_threads', 'out_dir', 'state',
                   'model_path', 'tag', 'config', 'resume_restart_lr', 'recalibrate', 'init_from'}
        restart_lr = getattr(args, 'resume_restart_lr', 0.0)
        if restart_lr > 0:
            ignored.update({'lr', 'lr_type', 'schedule_epochs'})
        if getattr(args, 'recalibrate', 0):
            ignored.update({'kappa_geo', 'kappa_kin', 'kappa_cog', 'calib_batches', 'calib_epoch',
                            'position_weight', 'reconstruction_weight'})
        for key, value in state['args'].items():
            if key not in ignored and getattr(args, key, None) != value:
                raise ValueError(f'Resume configuration changed: {key}')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        if ema.model is not None:
            ema.model.load_state_dict(state['ema'])
            ema.updates = state['ema_updates']
        lambdas, calibrated = state['lambdas'], state['calibrated']
        lambdas.setdefault('hist', 0.0)   # checkpoints saved before L_hist lack the key
        lambdas.setdefault('distill', 0.0)  # and before L_distill / L_geoseg
        lambdas.setdefault('geoseg', 0.0)
        start_epoch, best_epoch = state['epoch'] + 1, state['best_epoch']
        if restart_lr > 0:
            remaining = horizon - start_epoch
            if remaining < 1:
                raise ValueError('Restarted schedule must extend beyond the resumed epoch')
            for group in opt.param_groups:
                group['lr'] = group['initial_lr'] = restart_lr
            sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=remaining)
                     if args.lr_type == 'cosine' else torch.optim.lr_scheduler.MultiStepLR(
                         opt, milestones=[max(1, int(.75 * remaining)), max(1, int(.9 * remaining))], gamma=.1))
            stale = 0
        if getattr(args, 'recalibrate', 0):
            calibrated = False
        best_score, best_metrics, stale = state['best_score'], state['best_metrics'], state['stale']
        if restart_lr > 0:
            stale = 0
        history, elapsed_before = state['history'], state['elapsed_seconds']
        continuation = {'source': args.resume, 'restart_lr': restart_lr,
                        'recalibrate': bool(getattr(args, 'recalibrate', 0)),
                        'parent_args': {k: str(v) if isinstance(v, torch.device) else v
                                        for k, v in state['args'].items()}}
        torch.set_rng_state(state['torch_rng'].cpu())
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'].cpu(), device)
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        if not os.path.exists(args.model_path):
            raise FileNotFoundError('Resume requires the matching best checkpoint alongside .last.pth')
    for key in ('geo', 'kin', 'cog', 'hist', 'distill', 'geoseg'):
        # weight mode of L_hist disables the hinge penalty entirely
        if key == 'hist' and hist_weight > 0:
            setattr(trainer, 'lambda_hist', 0.0)
            continue
        setattr(trainer, f'lambda_{key}', lambdas[key] if getattr(args, f'use_{key}_reg') else 0.0)
    # resume dicts saved before the edge term existed lack the key
    setattr(trainer, 'lambda_edge', float(lambdas.get('edge', 0.0)) if edge_on else 0.0)
    print(f'[train] windows={len(train_ds)} batch={args.batch_size} '
          f'parameters={sum(p.numel() for p in model.parameters())/1e6:.2f}M '
          f'bf16={use_bf16(args.amp, device)} map={args.map_grid}/{model.map_mode} '
          f'selection={args.selection} start={start_epoch} target={args.epoch}', flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f'train_d{args.dataset_type}_{args.tag}.json')

    def to_device(batch):
        return tuple(t.to(device, non_blocking=cuda) for t in batch)

    for epoch in range(start_epoch, args.epoch):
        epoch_start = time.perf_counter()
        train_ds.set_epoch(epoch)
        generator.manual_seed(args.seed + epoch)
        model.train()
        loss_sum = torch.zeros((), device=device)
        n_samples, n_batches = 0, 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            groups = microbatches(batch)
            n = sum(group[0].shape[0] for group in groups)
            for group in groups:
                tensors = to_device(group)
                out = trainer(*tensors)
                group_n = tensors[0].shape[0]
                (out['loss'] * (group_n / n)).backward()
                loss_sum += out['loss'].detach() * group_n
            # One finite-gradient check, no per-batch .item() loss logging.
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            opt.step()
            ema.update(model)
            n_samples += n
            n_batches += 1
            if args.max_train_batches and n_batches >= args.max_train_batches:
                break
        if not n_batches:
            raise ValueError('Empty training loader')
        sched.step()
        train_loss = float(loss_sum / n_samples)
        train_seconds = time.perf_counter() - epoch_start
        if not calibrated and epoch + 1 >= args.calib_epoch and (
                any(getattr(args, f'use_{k}_reg') for k in
                    ('geo', 'kin', 'cog', 'hist', 'distill', 'geoseg'))
                or edge_on):
            lambdas = calibrate_lambdas(trainer, train_loader, args, device)
            for key in ('geo', 'kin', 'cog', 'hist', 'distill', 'geoseg'):
                if not getattr(args, f'use_{key}_reg'):
                    lambdas[key] = 0.0
                setattr(trainer, f'lambda_{key}', lambdas[key])
            setattr(trainer, 'lambda_edge',
                    float(lambdas.get('edge', 0.0)) if edge_on else 0.0)
            calibrated = True
            print(f'[calib] {lambdas}', flush=True)
        last = epoch + 1 == args.epoch
        noise_check = (epoch + 1) % args.val_every == 0 or last
        metric_check = args.selection == 'metrics' and ((epoch + 1) % args.val_metric_every == 0 or last)
        row = {'epoch': epoch + 1, 'train_loss': train_loss, 'train_seconds': train_seconds,
               'windows_per_second': n_samples / train_seconds, 'lr': opt.param_groups[0]['lr']}
        model.eval()
        if noise_check or metric_check:
            with ema.apply(model), torch.no_grad():
                if noise_check:
                    total, count = torch.zeros((), device=device), 0
                    with fixed_torch_seed(args.val_seed, device):
                        for batch in val_loader:
                            tensors = to_device(batch)
                            miss = trainer(*tensors, compute_aux=False)['miss']
                            total += miss * tensors[0].shape[0]
                            count += tensors[0].shape[0]
                    row['val_noise'] = float(total / count)
                if metric_check:
                    score, metrics = validate_completions(args, model, data, geo, loc_window,
                                                          metric_loaders, references)
                    row.update(score=score, metrics=metrics)
                elif args.selection == 'noise' and noise_check:
                    score, metrics = row['val_noise'], None
                else:
                    score, metrics = None, None
                if score is not None:
                    if not np.isfinite(score):
                        raise FloatingPointError('Non-finite validation score')
                    significant = score < best_score - args.min_delta
                    if score < best_score:
                        best_score, best_epoch, best_metrics = score, epoch + 1, metrics
                        save_checkpoint(args.model_path, model, args, lambdas, data.scaler, loc_window,
                                        selection={'score': score, 'epoch': best_epoch, 'metrics': metrics,
                                                   'split': 'validation', 'val_ids': val_ids})
                    stale = 0 if significant else stale + 1
        row['epoch_seconds'] = time.perf_counter() - epoch_start
        history.append(row)
        elapsed = elapsed_before + time.perf_counter() - started
        summary = {'args': {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(args).items()},
                   'best_score': best_score if np.isfinite(best_score) else None,
                   'best_epoch': best_epoch, 'best_metrics': best_metrics,
                   'elapsed_seconds': elapsed, 'history': history, 'continuation': continuation,
                   'validation_references': references,
                   'validation_windows': [data.train_windows[i].window_id for i in val_ids],
                   'training_windows': ([w.window_id for w in windows] if raw_mode else
                                        [data.train_windows[i].window_id for i in data.train_ids]),
                   'validation_all_windows': [data.train_windows[i].window_id for i in data.val_ids],
                   'kin_floor_auto': kin_floor_auto,
                   'raw_training': raw_stats,
                   'metric_aggregation': 'pooled_rmse_v2'}
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(f'[epoch {epoch+1}/{args.epoch}] loss={train_loss:.5f} '
              f'train={train_seconds:.1f}s total={row["epoch_seconds"]:.1f}s '
              f'val={row.get("val_noise", "-")} score={row.get("score", "-")} '
              f'best={best_score:.5f}@{best_epoch}', flush=True)
        # Persist a resumable latest state only when a best checkpoint exists.
        if (noise_check or metric_check or last) and best_epoch >= 0:
            atomic_save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'scheduler': sched.state_dict(), 'ema': ema.model.state_dict() if ema.model else None,
                'ema_updates': ema.updates, 'lambdas': lambdas, 'calibrated': calibrated,
                'epoch': epoch, 'best_epoch': best_epoch, 'best_score': best_score,
                'best_metrics': best_metrics, 'stale': stale, 'history': history,
                'elapsed_seconds': elapsed, 'args': vars(args).copy(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(device) if cuda else None,
                'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}, last_path)
        if (args.early_stop_patience > 0 and epoch + 1 >= args.min_epochs
                and stale >= args.early_stop_patience):
            print('[train] early stop: validation did not improve', flush=True)
            break
    return args.model_path
