"""GADiff entry point (CEA paper version).

Usage examples (run from experiments/CEAJ):
    python MainCondition.py                              # train + eval on D1 (default)
    python MainCondition.py --dataset_type 2 --state all # train + eval on D2
    python MainCondition.py --state eval                 # evaluation only
    python MainCondition.py --epoch 800 --state all      # full training run
"""
import os
import json
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from args import args, parser  # noqa: E402
from ais_dataset import AISDataset  # noqa: E402
from land_mask_utils import GeoContext  # noqa: E402
from DiffusionFreeGuidence.TrainCondition import evaluate, train  # noqa: E402

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# Starting recipes transferred from the old split; NOT tuned vdsplit results.
# Applied only for parameters not explicitly given on the CLI or via --config.
TUNED = {
    1: dict(
        data_path="../data/new-data/vdsplit/train9339", test_data_path="../data/new-data/vdsplit/test9339",
        land_mask_path="../data/geographic/land_mask_gshhsf_osmwater_100m.npz",
        batch_size=64, map_grid=192, position_weight=4.0, kappa_kin=0.1,
        epoch=192, early_stop_patience=0, min_epochs=48, val_metric_every=4,
        metric_ratio_weights="0.2,0.3,0.5",
        abar_proj_threshold=0.5),
    2: dict(
        data_path="../data/new-data/vdsplit/train1933", test_data_path="../data/new-data/vdsplit/test1933",
        land_mask_path="../data/geographic/land_mask2_gshhsf_100m.npz",
        batch_size=32, map_grid=192, position_weight=8.0, kappa_kin=0.3,
        epoch=160, early_stop_patience=8, min_epochs=64, val_metric_every=8,
        abar_proj_threshold=0.7),
}


def apply_dataset_overrides() -> None:
    """Apply starting defaults, preserving explicit CLI/config choices.

    Train/eval use the same vdsplit checkpoint; old-split weights require an
    explicit path and must not silently become vdsplit evaluation results.
    """
    tuned = TUNED[args.dataset_type]
    given = set()
    for token in sys.argv[1:]:
        flag = token.split('=')[0]
        action = parser._option_string_actions.get(flag)
        if action is not None:
            given.add(action.dest)
        elif token.startswith('-b') and not token.startswith('--'):
            given.add('batch_size')  # argparse also accepts -b16
    if args.config:
        with open(args.config, encoding='utf-8') as f:
            given.update(json.load(f))
    for key, value in tuned.items():
        if key not in given:
            setattr(args, key, value)
    if args.train_data_mode == 'raw':
        for key in ('data_path', 'test_data_path'):
            if key not in given:
                setattr(args, key, getattr(args, key).replace('/vdsplit/', '/vdsplit_raw/'))
    if "model_path" not in given:
        suffix = '_global_local' if args.map_mode == 'global_local' else ''
        args.model_path = os.path.join(os.path.dirname(__file__),
                                      f"weights/gadiff_d{args.dataset_type}_{args.tag}{suffix}.pth")
    # Built-in paths work from either the repository root or this directory.
    # Explicit user paths retain normal working-directory-relative semantics.
    for key in ('data_path', 'test_data_path', 'land_mask_path', 'out_dir'):
        if key not in given:
            setattr(args, key, os.path.normpath(os.path.join(os.path.dirname(__file__),
                                                           getattr(args, key))))
    if not args.raw_data_path:
        args.raw_data_path = os.path.normpath(os.path.join(os.path.dirname(__file__),
                                f'../data/raw/noaa/filtered/d{args.dataset_type}'))


def main() -> None:
    apply_dataset_overrides()
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    # Cache keyed by mask file stem: the legacy 7200x7200 masks and the new
    # 100m GSHHG-f hires masks must never share an SDF cache (different grids,
    # different d0). The legacy sdf_d{1,2}.npz were copied to stem-based names
    # when this changed, so runs on the legacy masks stay cached.
    stem = os.path.splitext(os.path.basename(args.land_mask_path))[0]
    cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
    sdf_cache = os.path.join(cache_dir, f"sdf_{stem}.npz")
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[setup] dataset_type={args.dataset_type} device={args.device}")
    test_path = args.test_data_path if args.state in ('eval', 'all') else None
    loader = AISDataset.from_prepared_raw if args.train_data_mode == 'raw' else AISDataset
    data = loader(args.data_path, test_path, window=args.window_size, val_frac=args.val_frac,
                  norm_mode=getattr(args, 'norm_mode', 'minmax'))
    if args.train_data_mode == 'raw':
        torch.backends.cudnn.benchmark = False  # avoid per-length convolution autotuning
        print(f'[data] prepared raw optimization windows={len(data.raw_train_windows)}')
    print(f"[data] train={len(data.train_ids)} val={len(data.val_ids)} "
          f"test={len(data.test_windows)} windows (L={args.window_size})")
    geo = GeoContext(args.land_mask_path, sdf_cache=sdf_cache,
                     band_m=args.proj_band_m, interior_stride=args.proj_interior_stride)
    print(f"[geo] mask {geo.sdf.H}x{geo.sdf.W}, d0={geo.d0_m:.0f} m")

    if args.state in ("train", "all"):
        train(args, data, geo)
    if args.state in ("eval", "all"):
        evaluate(args, data, geo)


if __name__ == "__main__":
    main()
