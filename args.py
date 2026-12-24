"""Hyperparameters for GADiff (CEA journal version).

Every default below maps to a construct in the paper
《地理感知约束的AIS航迹连续缺失补全方法》(GADiff).  Where the paper leaves a
value open, the chosen default and its rationale are noted in the help text
and in README.md (section "参数核定").
"""
import argparse
import json
import torch

parser = argparse.ArgumentParser(description='GADiff: geography-aware conditional diffusion for AIS trajectory completion (CEA paper)', allow_abbrev=False)

# ---------------------------------------------------------------- data
data_group = parser.add_argument_group('data')
data_group.add_argument('--train_data_mode', default='raw', choices=['raw', 'sampled'],
                        help='raw reads cleaned variable-length CSVs from vdsplit_raw; sampled uses vdsplit')
data_group.add_argument('--raw_data_path', default='', type=str,
                        help='legacy online-recovery/pilot parquet path; prepared CSV training does not use it')
data_group.add_argument('--raw_max_sog_kn', default=60., type=float)
data_group.add_argument('--raw_max_implied_kn', default=80., type=float,
                        help='position-jump threshold in knots, with 100m jitter allowance')
data_group.add_argument('--dataset_type', default=1, type=int, choices=[1, 2],
                        help='1 = D1 inland lake (new-data train9339/test9339 + 100m mask), '
                             '2 = D2 ocean strait (new-data train1933/test1933 + 100m mask)')
data_group.add_argument('--data_path', default='../data/new-data/vdsplit_raw/train9339', type=str,
                        help='MainCondition selects vdsplit_raw/train1933 for dataset_type=2')
data_group.add_argument('--test_data_path', default='../data/new-data/vdsplit_raw/test9339', type=str)
data_group.add_argument('--land_mask_path', default='../data/geographic/land_mask_gshhsf_osmwater_100m.npz',
                        type=str, help='GSHHG-f 100m hires mask (tuned setup); '
                             'MainCondition swaps in land_mask2_gshhsf_100m.npz for dataset_type=2')
data_group.add_argument('--window_size', default=60, type=int,
                        help='validation/test length and training-gap reference grid; raw training stays variable-length')
data_group.add_argument('--val_frac', default=0.1, type=float,
                        help='fraction of training windows held out for checkpoint '
                             'selection, split by vessel (MMSI) hash')
data_group.add_argument('--norm_mode', default='minmax', choices=['minmax', 'iso'],
                        help='minmax = paper per-channel MinMax; iso = additionally rescale '
                             'lon/lat channels so metre-per-normalized-unit is equal (fixes '
                             'the lon-error dominance when the region spans more E-W than '
                             'N-S, e.g. 1.73x lon/lat MAE on D1 r0.8). Requires retraining; '
                             'checkpoints carry the rescaled scaler automatically')

# ------------------------------------------------- gap construction (Sec. 2.1)
gap_group = parser.add_argument_group('gap')
gap_group.add_argument('--train_ratio_min', default=0.2, type=float,
                       help='training gap ratio ~ U[rmin, rmax] (single model covers the '
                            '0.2/0.5/0.8 evaluation ratios of Sec. 3.1)')
gap_group.add_argument('--train_ratio_max', default=0.8, type=float)
gap_group.add_argument('--train_gap_jitter', default=2, type=int,
                       help='+- window positions of training-gap center jitter (keeps the '
                            'gap "中部" per Sec. 3.1 while avoiding fixed-position overfit)')
gap_group.add_argument('--eval_ratios', default='0.2,0.5,0.8', type=str,
                       help='comma list; evaluation missing ratios (paper Sec. 3.1)')
gap_group.add_argument('--val_ratio', default=0.5, type=float,
                       help='gap ratio of the validation split used for checkpoint '
                            'selection (align selection with the ratio that matters '
                            'most, e.g. 0.8; default keeps the paper protocol)')
gap_group.add_argument('--sample_repeats', default=5, type=int,
                       help='R independent reverse-diffusion repeats per evaluation setting')

# ---------------------------------------------------------------- model
arch_group = parser.add_argument_group('model')
arch_group.add_argument('--dim', default=64, type=int, help='U-Net base width (bottleneck 4*dim=256)')
arch_group.add_argument('--dim_mults', default='1,2,4', type=str, help='U-Net channel multipliers')
arch_group.add_argument('--mstg_kernels', default='3,5,9', type=str,
                        help='k1<k2<k3 of the multi-scale temporal gating branches (Sec. 2.2). '
                             'Bottleneck length is L/4=15, so 3/5/9 cover local maneuver, '
                             'short-term fluctuation and route trend')
arch_group.add_argument('--map_grid', default=192, type=int,
                        help='h=w of the global/coarse map (legacy single map when map_mode=single)')
arch_group.add_argument('--map_encoder_dim', default=64, type=int, help='output width of E_phi (condition vector g)')
arch_group.add_argument('--map_mode', default='single', choices=['single', 'global_local'],
                        help='global_local: coarse global map plus two fine observed-anchor crops; '
                             'single: legacy default; new configs/global_local_* enable both scales')
arch_group.add_argument('--map_local_grid', default=128, type=int,
                        help='h=w of each fine anchor crop')
arch_group.add_argument('--map_local_km', default=25.6, type=float,
                        help='side length of each fine anchor crop in km (25.6/128 = 200m per pixel)')
arch_group.add_argument('--map_sdf_cond', default=0, type=int,
                        help='1 appends a normalized SDF distance-field channel to '
                             'the single-mode map condition (B x 2 x grid x grid); '
                             'defaults OFF (legacy binary-only input contract)')
arch_group.add_argument('--use_selfcond', default=0, type=int,
                        help='1 appends a per-position normalized SDF channel to the '
                             'denoiser input (observed rows: true d~; missing rows: d~ of '
                             'this step x0_hat from a first pass) — navigability '
                             'self-conditioning; in_channels becomes 3C+1; defaults OFF')

# ------------------------------------------------------- geographic priors
geo_group = parser.add_argument_group('geo')
geo_group.add_argument('--tau_m', default=200.0, type=float,
                       help='tau: shoreline buffer margin [m] for L_geo and P_tau (paper Sec. 2.3/2.4, '
                            'value >= one grid cell of both masks)')
geo_group.add_argument('--raw_tau_m', default=0.0, type=float,
                       help='in-loop raw-basis chord constraint: margin [m] enforced on the hidden '
                            'raw-message positions inside the reverse diffusion (SDF gradient flow, '
                            'corrections scattered back to the bracketing grid states); 0 = off '
                            '(legacy chain unchanged)')
geo_group.add_argument('--raw_abar_threshold', default=0.5, type=float,
                       help='alpha_bar level that activates the raw-basis chord constraint; lower '
                            'values start enforcement earlier in the reverse process (more '
                            're-denoising rounds for the network to reroute coherently)')
geo_group.add_argument('--geo_waypoints', default=0, type=int,
                       help='geodesic waypoint rerouting: number of pseudo-observed grid states '
                            'injected per violating stretch (shortest water path between the legal '
                            'endpoints; the sampler harmonizes a smooth trajectory through them); '
                            '0 = off')
geo_group.add_argument('--fusion_water_gate', default=0, type=int,
                       help='do-no-harm water gate in fuse_window: revert gap points that the '
                            'taper/Hermite fusion pushed onto land back to the (in-water) ensemble '
                            'value; 0 = off (legacy fusion unchanged)')
geo_group.add_argument('--loc_window_factor', default=1.5, type=float,
                       help='l = factor * p99(|p_b - p_a| at ratio 0.8 over the train split), '
                            'rounded up -- "l 覆盖最大缺口时长下的可达范围" (Sec. 2.2)')
geo_group.add_argument('--loc_window_km', default=0.0, type=float,
                       help='manual override of the local window side length l [km]; 0 = auto')
geo_group.add_argument('--proj_band_m', default=2000.0, type=float,
                       help='Q_tau keeps all qualified cells within this distance of the coast; '
                            'deeper interior cells are subsampled (stride below) to bound the '
                            'nearest-neighbour index size. Projection granularity stays ~1 cell')
geo_group.add_argument('--proj_interior_stride', default=6, type=int,
                       help='subsampling stride of deep-water Q_tau cells (both datasets are '
                            '7200x7200 masks; ~9M-44M water cells cannot all enter the index)')

# ------------------------------------------------------------- diffusion
diff_group = parser.add_argument_group('diffusion')
diff_group.add_argument('--T', default=100, type=int, help='diffusion steps')
diff_group.add_argument('--schedule_name', default='cosine', choices=['cosine', 'linear'], type=str,
                        help='paper Sec. 2.4 requires alpha_bar_T "足够小"; cosine gives '
                             'alpha_bar_T ~ 1e-3 at T=100, linear(1e-4,0.028) only ~0.25')
diff_group.add_argument('--beta_1', default=1e-4, type=float, help='linear schedule start (unused for cosine)')
diff_group.add_argument('--beta_T', default=0.028, type=float, help='linear schedule end (unused for cosine)')
diff_group.add_argument('--cosine_s', default=0.008, type=float, help='cosine schedule offset s')
diff_group.add_argument('--abar_proj_threshold', default=0.5, type=float,
                        help='t_proj = max{t : alpha_bar_t >= threshold}; the projection P_tau '
                             'is active for t <= t_proj (Sec. 2.4 "阈值由噪声调度确定")')

# ------------------------------------------------- loss / calibration
loss_group = parser.add_argument_group('loss')
loss_group.add_argument('--reconstruction_weight', default=0.5, type=float,
                        help='weight of alpha_bar-weighted position x0 L1+L2 loss; '
                             'common metre scale fitted on train only; 0 disables')
loss_group.add_argument('--position_weight', default=1.0, type=float,
                        help='longitude/latitude noise-loss weight; 1 preserves the paper objective')
loss_group.add_argument('--lambda_edge', default=0.0, type=float,
                        help='gap-boundary dead-reckoning consistency loss '
                             '(anchor SOG/COG carried across [a,a+1] and [b-1,b]); fixes '
                             'the first-hidden-point freeze onto the head anchor '
                             '(measured head move-ratio ~0.20 vs tail ~0.96 on D1 r0.8). '
                             'Acts as the kappa for GradNorm calibration '
                             '(lambda = min(lambda_max, kappa*G_miss/G_edge)), like '
                             'kappa_geo/kin/cog; the raw term is orders above the noise '
                             'loss early, so it is NOT applied before calibration. '
                             '0 disables')
loss_group.add_argument('--curve_weight', default=0.0, type=float,
                        help='curvature weighting of the masked noise loss: turning '
                             'segments of the ground truth get up to (1+curve_weight)x '
                             'weight (counteracts corner-cutting in L-shaped routes); '
                             '0 keeps the uniform paper objective')
loss_group.add_argument('--kappa_geo', default=0.1, type=float,
                        help='kappa_geo: target auxiliary/main gradient ratio (Sec. 2.3)')
loss_group.add_argument('--kappa_distill', default=0.3, type=float,
                        help='kappa_distill: target ratio for the projection-teacher '
                             'distillation term (soft P_tau teacher)')
loss_group.add_argument('--kappa_geoseg', default=0.3, type=float,
                        help='kappa_geoseg: target ratio for the segment barrier term')
loss_group.add_argument('--distill_iters', default=5, type=int,
                        help='gradient-flow iterations of the soft projection teacher')
loss_group.add_argument('--barrier_s', default=100.0, type=float,
                        help='segment barrier scale s [m]: exp(-d~/s) at gap interval midpoints')
loss_group.add_argument('--kappa_kin', default=0.1, type=float, help='kappa_kin')
loss_group.add_argument('--kappa_cog', default=0.02, type=float,
                        help='kappa_cog (paper: "对于航向平滑项，采用较小的 kappa_cog")')
loss_group.add_argument('--kappa_hist', default=0.3, type=float,
                        help='kappa_hist: target auxiliary/main gradient ratio for the '
                             'historical-density regularizer L_hist (GradNorm one-shot)')
loss_group.add_argument('--hist_theta', default=0.05, type=float,
                        help='hinge threshold theta_rho of L_hist: missing-point '
                             'predictions below this historical-density level are '
                             'penalized (density is q99-at-historical-points == 1.0)')
loss_group.add_argument('--hist_gate_truth', default=1, type=int,
                        help='1 = apply the L_hist hinge only at positions whose '
                             'GROUND-TRUTH point lies in the historical corridor '
                             '(rho(x0) >= hist_theta). Measured on D1/p2: 41-48% of '
                             'test-truth points sit in cold water, so the ungated '
                             'hinge spends half its pressure fighting real sparsely-'
                             'traveled routes; gating removes that conflict by '
                             'construction (training losses may see ground truth)')
loss_group.add_argument('--hist_weight', default=0.0, type=float,
                        help='>0 switches L_hist to loss-weight mode: missing-loss '
                             'positions get weight 1 + hist_weight * min(rho_truth, 1) '
                             '(historical-density-weighted supervision, train-only, '
                             'renormalized). The prior then decides WHERE supervision '
                             'is strong instead of pulling predictions toward lane '
                             'centres; the hinge penalty and its lambda are disabled. '
                             'Screened 2026-09-30: the hinge form was worse at 10/10 '
                             'matched epochs on D1')
loss_group.add_argument('--hist_density_path', default='', type=str,
                        help='npz built by hist_prior/build_history_data.py '
                             '(*_density.npz); required when use_hist_reg=1. Use the '
                             'TRAIN-split field: it covers test routes far better '
                             'than the raw-archive field (55-61% vs 9-11% at rho>=0.05)')
loss_group.add_argument('--lambda_max', default=1.0, type=float, help='cap on calibrated weights')
loss_group.add_argument('--kin_floor_m', default=0.0, type=float,
                        help='dead-zone floor (metres) for the kinematic consistency '
                             'penalty: inconsistencies below it are AIS measurement '
                             'noise and carry no gradient (0 = legacy squared penalty)')
loss_group.add_argument('--cog_floor_deg', default=0.0, type=float,
                        help='dead-zone floor (degrees) for the heading smoothness '
                             'penalty (0 = legacy squared penalty)')
loss_group.add_argument('--kin_floor_along_m', default=0.0, type=float,
                        help='split kinematic prior: dead-zone floor (metres) on the '
                             'along-track component (speed-channel error, distance run '
                             'along the velocity-implied course); anchored on the '
                             'observed-residual median (~38 m on D1). Either split '
                             'floor > 0 switches L_kin to the split form; both 0 keeps '
                             'the fused penalty')
loss_group.add_argument('--kin_floor_cross_m', default=0.0, type=float,
                        help='split kinematic prior: dead-zone floor (metres) on the '
                             'cross-track component (heading-channel error, lateral '
                             'drift off the velocity-implied course); observed-residual '
                             'median ~55 m on D1')
loss_group.add_argument('--use_kin_along_reg', default=1, type=int,
                        help='0 disables the along-track (speed-channel) half of the '
                             'split kinematic prior; fine-grained ablation switch')
loss_group.add_argument('--use_kin_cross_reg', default=1, type=int,
                        help='0 disables the cross-track (heading-channel) half of the '
                             'split kinematic prior; fine-grained ablation switch')
loss_group.add_argument('--kin_floor_alpha', default=0.0, type=float,
                        help='auto dead-zone anchor: >0 derives the kinematic dead-zone '
                             'floors at training start as alpha x quantile of the '
                             'TRAIN-split observed kinematic residuals ON THE TRAINING '
                             'GRID (per channel for the split form, on ||e|| for the '
                             'fused form), so no metre constant is hardcoded per '
                             'dataset. The explicit floor values in the config keep '
                             'their roles as form selectors (any split floor > 0 '
                             'selects the split form) and as fallbacks when alpha=0. '
                             'alpha=0.113 reproduces the validated 20 m fused dead zone '
                             'on D1 (20/177.2, the grid-space ||e|| median; the grid '
                             'statistic matters -- raw-interval medians are ~2x '
                             'smaller); 0 disables (explicit floors)')
loss_group.add_argument('--kin_floor_quantile', default=0.5, type=float,
                        help='quantile of the observed-residual distribution the auto '
                             'dead zone anchors on (0.5 = median, robust default)')
loss_group.add_argument('--eps_g', default=1e-8, type=float, help='epsilon_g in the calibration formula')
loss_group.add_argument('--calib_epoch', default=2, type=int,
                        help='one-shot gradient-norm calibration runs after this many warm-up epochs')
loss_group.add_argument('--calib_batches', default=8, type=int,
                        help='number of batches averaged for the gradient-norm statistics')

# ------------------------------------------------------------- training
train_group = parser.add_argument_group('training')
train_group.add_argument('--epoch', default=800, type=int)
train_group.add_argument('-b', '--batch-size', default=32, type=int,
                         help='small datasets (540/284 train windows) favour a smaller batch')
train_group.add_argument('--optimizer', default='adamw', choices=['adamw', 'adam'])
train_group.add_argument('--lr', default=1e-4, type=float,
                         help='warm-restart optimum measured on both datasets '
                              '(2026-09-18 round 4: 5e-5 and 2e-4 both worse)')
train_group.add_argument('--weight_decay', default=1e-4, type=float)
train_group.add_argument('--lr_type', default='cosine', choices=['multistep', 'cosine'])
train_group.add_argument('--grad_clip', default=1.0, type=float)
train_group.add_argument('--seed', default=42, type=int)
train_group.add_argument('--amp', default=1, type=int, choices=[0, 1],
                         help='1 = bfloat16 autocast around the denoiser forward/backward '
                              '(outputs cast back to fp32; everything outside the model '
                              'keeps fp32 numerics)')
train_group.add_argument('--val_every', default=5, type=int,
                         help='validate + checkpoint every N epochs (the final epoch always '
                              'validates); sparser validation speeds up screening')
train_group.add_argument('--cpu_threads', default=4, type=int)
train_group.add_argument('--ema_decay', default=0.995, type=float,
                         help='EMA of model parameters; 0 disables; saved checkpoints use EMA')
train_group.add_argument('--selection', default='metrics', choices=['metrics', 'noise'],
                         help='select by validation completion metrics or fixed-noise loss')
train_group.add_argument('--val_metric_every', default=20, type=int)
train_group.add_argument('--val_max_windows', default=48, type=int,
                         help='seeded vessel-balanced validation subset; 0 = all')
train_group.add_argument('--val_repeats', default=1, type=int)
train_group.add_argument('--val_seed', default=2718, type=int)
train_group.add_argument('--early_stop_patience', default=5, type=int,
                         help='metric validation checks without improvement; 0 disables')
train_group.add_argument('--min_epochs', default=40, type=int)
train_group.add_argument('--min_delta', default=0.001, type=float)
train_group.add_argument('--resume', default='', type=str,
                         help='resume a .last.pth training state, including optimizer/RNG/EMA')
train_group.add_argument('--init_from', default='', type=str,
                         help='fine-tune saved inference weights with a fresh optimizer')
train_group.add_argument('--resume_restart_lr', default=0.0, type=float,
                         help='explicitly restart the LR schedule when extending a finished budget; 0 preserves it')
train_group.add_argument('--recalibrate', default=0, type=int,
                         help='recalibrate auxiliary weights after the first resumed epoch')
train_group.add_argument('--schedule_epochs', default=0, type=int,
                         help='fixed LR schedule horizon for successive-halving; 0 = epoch')
train_group.add_argument('--max_train_batches', default=0, type=int,
                         help='debug/benchmark cap per epoch; 0 = full training')
train_group.add_argument('--metric_weights', default='0.80,0.05,0.05,0.05,0.05',
                         help='position, land-fall, speed, heading, kinematics group weights')
train_group.add_argument('--metric_ratio_weights', default='',
                         help='selection-score weights over sorted eval ratios; empty = equal '
                              'weighting (safe for arbitrary eval_ratios). MainCondition '
                              'injects the tuned 0.2,0.3,0.5 (0.8-dominant) per dataset')

# ------------------------------------------------------------- ablation
abl_group = parser.add_argument_group('ablation')
abl_group.add_argument('--use_geo_reg', default=1, type=int, help='0 disables L_geo (training-side)')
abl_group.add_argument('--use_distill_reg', default=0, type=int,
                       help='0 disables the projection-teacher distillation term (L_distill); '
                            'defaults OFF so legacy configs keep their exact objective')
abl_group.add_argument('--use_geoseg_reg', default=0, type=int,
                       help='0 disables the segment barrier term (L_geoseg); defaults OFF')
abl_group.add_argument('--use_hist_reg', default=0, type=int,
                       help='1 enables L_hist: hinge penalty on missing-point predictions '
                            'in low historical-density water (training-side; needs '
                            'hist_density_path)')
abl_group.add_argument('--use_kin_reg', default=1, type=int, help='0 disables L_kin')
abl_group.add_argument('--use_cog_reg', default=1, type=int, help='0 disables L_cog')
abl_group.add_argument('--use_map_cond', default=1, type=int, help='0 replaces E_phi(A_loc) with time-only conditioning')
abl_group.add_argument('--use_mstg', default=1, type=int, help='0 removes the multi-scale temporal gating module')
abl_group.add_argument('--use_proj', default=1, type=int,
                       help='0 disables both sampling P_tau and final raw-output projection')

# ---------------------------------------------------------------- runtime
run_group = parser.add_argument_group('runtime')
run_group.add_argument('--state', default='train', choices=['train', 'eval', 'all'], type=str)
run_group.add_argument('--config', default='', type=str,
                       help='load best_config.json; explicit CLI flags take precedence')
run_group.add_argument('--device', default=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), type=str)
run_group.add_argument('--model_path', default='', type=str,
                       help='default: weights/gadiff_d{dataset_type}_{tag}.pth')
run_group.add_argument('--out_dir', default='results', type=str)
run_group.add_argument('--num_workers', default=0, type=int)
run_group.add_argument('--eval_batch', default=64, type=int)
run_group.add_argument('--eval_protocol', default='grid', choices=['grid', 'raw'],
                       help="grid: score on the uniform resampled grid (legacy); "
                            "raw: additionally score predictions mapped back to the "
                            "hidden raw message times against the raw CSV rows with "
                            "the baseline mask convention (benchmark-unified)")
run_group.add_argument('--repaint_loops', default=0, type=int,
                       help='RePaint-style harmonization loops after the reverse '
                            'pass (0 = off); each loop re-noises the final gap '
                            'estimate to --repaint_jump and re-denoises to zero')
run_group.add_argument('--repaint_jump', default=25, type=int,
                       help='noise level (diffusion step, 1..T) of each repaint loop')
run_group.add_argument('--infer_ensemble', default=0, type=int,
                       help='K draws per raw-protocol run fused into one prediction '
                            '(posterior-mean ensemble + anchor taper + adaptive '
                            'Hermite fusion); 0 keeps the legacy single-sample path')
run_group.add_argument('--ensemble_reduce', default='mean', choices=['mean', 'median'],
                       help="reduction across the K ensemble draws: 'mean' = posterior "
                            "mean (RMSE-optimal); 'median' = pointwise median "
                            "(MAE-optimal, trims heavy-tailed wild draws)")
run_group.add_argument('--infer_taper', default=1, type=int,
                       help='1 = cosine anchor-mismatch taper on the fused curve')
run_group.add_argument('--infer_hermite', default=1, type=int,
                       help='1 = adaptive cubic-Hermite kinematic fusion; the weight '
                            'per ratio is fitted on validation windows at eval time')
run_group.add_argument('--fusion_val_max_windows', default=96, type=int,
                       help='validation-window cap for the fusion-weight fit; 0 = all')
run_group.add_argument('--fusion_rmse_weight', default=0.25, type=float,
                       help='alpha in the fusion-weight objective MAE + alpha*RMSE '
                            '(0 = pure MAE); keeps the fit MAE-dominated')
run_group.add_argument('--hist_fusion_beta', default=0.0, type=float,
                       help='>0 enables the historical-prior ensemble fusion: in '
                            'windows whose OBSERVED anchors sit in the historical '
                            'corridor (mean density >= hist_fusion_anchor_theta), '
                            'the K ensemble draws are reduced by a corridor-'
                            'consistency weighted mean instead of the plain mean '
                            '(weight exp(beta * mean gap density of the draw)). '
                            'The beta is fitted on validation windows over the '
                            'grid {0, 2, 4, 8, 16} (0 can win = off); requires '
                            'hist_density_path. Measured headroom on the kept '
                            'final-method completions: 36%/12.6% of hot-window '
                            'error mass sits on cold-water excursions (D1/p2) '
                            'with 93.5%/84.8% anchor->truth route persistence')
run_group.add_argument('--hist_fusion_anchor_theta', default=0.05, type=float,
                       help='mean observed-density threshold of the anchor gate '
                            'for the historical-prior ensemble fusion (global mode)')
run_group.add_argument('--hist_fusion_mode', default='global',
                       choices=['global', 'cond'],
                       help="density source of the historical-prior ensemble "
                            "fusion: 'global' = static train-split density "
                            "field (anchor-gated); 'cond' = per-window "
                            "CONDITIONAL density rho(p|C) retrieved from the "
                            "train corpus by the observed anchors (position/"
                            "heading/speed + gap duration; retrieval success "
                            "is the gate). Pre-screen truth coverage at "
                            "rho>=0.3: cond 88%/91% vs global 6%/28% (D1/p2)")
run_group.add_argument('--hist_corpus_path', default='', type=str,
                       help='train-split segment corpus npz (built by '
                            'hist_prior/build_history_data.py) for '
                            'hist_fusion_mode=cond')
run_group.add_argument('--eval_max_windows', default=0, type=int,
                       help='>0 caps the number of evaluation windows (smoke runs)')
run_group.add_argument('--skip_csi', default=0, type=int,
                       help='1 = skip the deterministic CSI reference in evaluate() '
                            '(identical on every repeat; pure screening speedup)')
run_group.add_argument('--tag', default='vdsplit_raw_clean', type=str, help='experiment tag used in result filenames')
run_group.add_argument('--sampler', default='ddpm', choices=['ddpm', 'ddim'])
run_group.add_argument('--sampling_steps', default=20, type=int,
                       help='DDIM inference steps only; does not change training T')
run_group.add_argument('--ddim_eta', default=0.0, type=float)

_config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_config_parser.add_argument('--config', default='')
_config_path = _config_parser.parse_known_args()[0].config
if _config_path:
    with open(_config_path, encoding='utf-8') as _f:
        _config = json.load(_f)
    _valid_keys = {a.dest for a in parser._actions} | {'input_size'}
    if set(_config) - _valid_keys:
        raise ValueError(f'Unknown config keys: {set(_config) - _valid_keys}')
    parser.set_defaults(**_config)
    # Pre-multiscale experiment configs must keep their original architecture.
    # Explicit CLI --map_mode still overrides this legacy fallback.
    if 'map_mode' not in _config:
        parser.set_defaults(map_mode='single')
args, _ = parser.parse_known_args()

# Derived attributes (kept as plain attributes; argparse.Namespace is mutable by design)
args.input_size = 5  # x_i = [lon, lat, sin(psi), cos(psi), sog]  (Sec. 2.1)
if not args.model_path:
    args.model_path = f'weights/gadiff_d{args.dataset_type}_{args.tag}.pth'


def parse_float_list(s: str) -> tuple:
    return tuple(float(x) for x in str(s).split(',') if x.strip())


def parse_int_list(s: str) -> tuple:
    return tuple(int(x) for x in str(s).split(',') if x.strip())
