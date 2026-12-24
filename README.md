# GADiff — 地理感知约束的 AIS 航迹连续缺失补全（CEA 论文版实验代码）

2026-09-23：增加全局粗图＋双锚点局部细图，D1/D2 各一套权重覆盖多种缺失率。新配置、运行命令及旧权重兼容规则见 [双尺度地图说明](GLOBAL_LOCAL_MAPS.md)。

2026-09-21：D1 默认地图网格提高到 192；原始时间戳补全增加最终缺失点投影，
正式评估自动保存每条轨迹、每次采样的完整结果。配置兼容性与输出字段见
[补全结果记录说明](COMPLETION_OUTPUTS.md)。

当前默认入口使用 `../data/new-data/vdsplit` 的训练范围，从
`../data/raw/noaa/filtered/d{1,2}` 恢复原始变长轨迹，清理异常点，并使用逐段真实 Δt。
验证和测试仍按原来的 60 点流程处理。训练保留位置重建 L1+L2 损失。
实现和有限预算比较见 [原始轨迹训练说明](RAW_TRAINING.md)。
2026-09-20 的实现分析、修复、参数说明和验证范围见
[代码检查报告](REVIEW_20260920.md)。下文旧划分的最优配置和性能数字属于历史实验，
不代表 vdsplit 上的性能；默认评估也不再自动载入历史权重。

依据论文《地理感知约束的 AIS 航迹连续缺失补全方法》（GADiff，
*Computer Engineering and Applications* 投稿版）实现的全新实验代码。
代码结构复用 `experiments/trajdiff-improved/`（老版本保持原样、未改动），
数据使用 `experiments/data/processed/{train672,test672}`（D1 内陆湖）与
`{train354,test354}`（D2 海洋），地理先验使用
`experiments/data/geographic/land_mask{,2}.npz`。

## 快速开始

### 2026-09-18：继续调参（四轮 + 跨阶段终选）

数据统一使用 canonical 目录 `../data/new-data/{train9339,test9339}`（D1）与
`{train1933,test1933}`（D2）；与旧聚类输出路径文件集合一致、前 5 列逐字符相同。

- 第一轮（search → refine → position → converge → sampler）之上，本次追加四轮：
  `tune2_search.py`（延长收敛 / 缺口分布偏移 U[0.5,0.8] / 位置权重 8 / D2 EMA 暖启 / 自动组合，
  以及推理期 use_proj × abar_proj_threshold 消融）；
  `tune3_extend.py`（触顶臂再延长 +96/+60 epoch）；
  `tune4_sensitivity.py`（最终胜者上的续训学习率 5e-5/2e-4、λ_max=0.3 敏感性；
  D2 另设 160ep 长跑道 deep 臂）；
  `finalize_best.py`（跨阶段按全验证协议统一终选）。
- 第二轮起选优准则按用户要求改为缺失率加权 0.2/0.5/0.8 = 0.2/0.3/0.5（0.8 主导），
  经 `--metric_ratio_weights` 打通（空值保持等权，向后兼容）。
- 最终配置：`results/final_best_d{1,2}.json`（D1=tune3 extend2.selected、D2=tune4 deep）。
  全验证 hav MAE@0.8：D1 11.59 km（CSI 24.81）、D2 8.71 km（CSI 6.06），LFR 全 0。
  独立测试集结果见 [调参报告](results/tuning_report_20260918.md) 的测试集小节（不用于选参）。
- 消融明细（逐变体原始数字，含第一轮位置权重/采样器/学习率）：
  [ablation_summary_20260918.csv](results/ablation_summary_20260918.csv) 与同名 .md。

实测要点：两个数据集的胜者都在训练预算截断时仍在改善，触顶延长是最有效的单一手段
（D1@0.8 19.2→14.1→11.1 km；D2@0.8 13.2→11.0→8.8 km）；EMA 对 D2 有效、对 D1 中性；
位置权重饱和于 4（8 劣化）；学习率 1e-4 暖重启为局部最优（5e-5/2e-4 均劣化）；
κ_geo/κ_kin 因校准公式 λ=min{λ_max, κ·Ḡ_miss/Ḡ_k} 饱和而失效，λ_max=1.0 已是最优（0.3 劣化）；
关闭水域投影会使 LFR 飙升（D1 0→18.6%）且不改善位置精度——投影必要且无损；
ᾱ 投影阈值 0.3/0.5/0.7 差异很小（0.7 略优）。

新增训练选项：

- `--resume_restart_lr`：从完整 `.last.pth` 保留优化器动量续训，并明确重启学习率调度。
- `--recalibrate 1`：续训后重新标定辅助损失权重，适用于改变 κ / λ_max 的实验。
- `--init_from path.pth`：从已选中的模型权重微调，重新初始化优化器；不能同时使用 `--resume`。
  换数据路径或开启 EMA 必须走此路径（resume 的一致性检查会拒绝这两类变更）。
- `--position_weight`：经纬度两通道噪声损失的权重，默认 1 保持原公式。
  加权后用 `(2*w+3)*K` 归一化；所有指标仍按原物理单位报告。
- `--metric_ratio_weights`：选优分数的缺失率加权（逗号分隔、对齐排序后的 eval ratios）；
  空值等权。仅影响选模/选臂，不改变训练目标。

最终配置用于加载已选权重。复现训练时应保留日志中的多阶段学习率和初始化来源，
不能把最后一阶段学习率当成从头训练的完整方案。独立测试命令见报告，测试结果不用于选参。

2026-09-20：上述最优参数已固化为代码默认（`MainCondition.TUNED` 按数据集注入 CLI/config
未显式给出的参数；`--state eval` 不带 `--model_path` 时默认加载对应最终权重
`weights/tune3_d1_20260918/extend2.selected.pth` / `weights/tune4_d2_20260918/deep.pth`，
训练态仍用通用命名不覆盖调参权重）。全局 `--metric_ratio_weights` 默认空（等权，
兼容任意 `--eval_ratios`），0.8 优先加权由 TUNED 注入。

### 2026-09-17：new-data 加速与位置/落陆率优先调参

推荐使用验证集逐轮筛选，D1、D2 在同一张显卡上**顺序运行**：

```bash
python search_driver.py --dataset 1,2 --stages 6,18,60
```

每组参数独立初始化。先对 8 组参数短训，再保留较好配置续训，最终用完整
DDPM、独立采样种子和更大的验证子集复核。训练数据、SDF、投影索引在同一
数据集的试验间复用。原 `run_nd_search_d1.sh` / `d2.sh` 已转到这一流程。
不要同时启动两个脚本占用同一块显卡。

小预算实际筛选（仍使用全部训练窗口，不能代替充分收敛实验）：

```bash
python search_driver.py --dataset 1,2 --stages 2,6,18 --max_trials 4 --final_windows 96
```

本次实际划分下，batch=64 时 D1 每轮约 103 次更新，D2 每轮约 22 次。
因此相同 epoch 不代表相同训练充分程度，D2 的 18 轮只适合作初筛。
要给 D2 接近 D1 18 轮的更新预算，可单独运行
`python search_driver.py --dataset 2 --stages 8,24,90 --max_trials 4`，
是否采用更长训练仍由验证指标决定。

输出位于 `results/search_d{1,2}_时间戳/`：

- `manifest.json`：完整参数与训练/验证窗口清单。
- `train_d*_*.json`：每轮耗时、吞吐、损失、验证指标和 CSI 归一化参照。
- `screening.json`：各阶段排名及 Pareto 标记（所有缺失比例、所有指标都不被另一配置支配）。
- `final_validation.json`：最终 DDPM 验证结果；`best_config.json`：本次候选中的优选配置。
- `failures.json`：失败试验详情；不会混入上一次搜索的结果。

默认选优权重按指标组分配：**位置 60%、落陆率 25%、航速 5%、航向 5%、运动学 5%**。
位置组包括经纬度和 Haversine 的 MAE/RMSE。每项按同一验证集上的 CSI 误差归一化，
并使用固定下限避免 CSI 误差为零时除零；0.2/0.5/0.8 三种缺失比例等权。
这是一项明确的折中目标，不能保证每个单项同时达到最小值，需结合原始指标和 Pareto 标记判断。
验证子集按船舶均衡抽取，固定噪声种子；整个搜索过程不读取测试集。

选定配置后仅评估一次测试集（把路径换成实际生成的 JSON）：

```bash
python MainCondition.py --config results/search_d1_时间戳/best_config.json --state eval --eval_max_windows 0 --sample_repeats 5
```

也可在搜索命令追加 `--test_best`，只对最终优选配置进行全测试集评估。
独立测试结果不能再用于挑参数。命令行显式参数优先于 JSON。

加速改动及边界：

1. 支持的 CUDA GPU 自动使用 BF16；CPU/不支持 BF16 的设备回退 FP32。融合 AdamW、
   pinned memory、非阻塞传输及按轮汇总损失，减少开销。`--amp 0` 可作数值对照。
2. 采样中地图编码每批只算一次，FP32 相同权重和随机种子下与旧实现输出完全一致。
3. 投影索引按实际 `tau_m` 延迟构建，先筛合格候选，再执行最近邻查询，避免重复扩张 k。
4. `map_grid=96`、batch=64/128 作为候选实测，不假定大 batch 或线性放大学习率必然更好。
5. EMA 默认 0.995，起始衰减自适应；验证固定噪声并保护训练随机状态，支持指标早停。
6. `.pth` 保存验证最优 EMA；`.last.pth` 保存模型、优化器、调度器、EMA、随机状态，
   阶段晋级从最后一轮续训。需要手动续训时保持 `--schedule_epochs` 和其他实验参数一致。
7. DDIM 的 `--sampling_steps` 只影响推理，不改变训练 `T`。筛选默认 DDIM 20 步，
   最终复核保持 DDPM 全步；缩短采样可能改变指标，不能把筛选值当正式结果。

正确性修复：参数不再跨试验继承；缩放器和局部地图尺寸只用训练划分计算；
按指定长度重采样；验证损失按样本数加权；推理读取权重中的调度/归一化；
保留所有观测点（包括超出训练 MinMax 范围的点）；最终水域投影后不再截断坐标。
RMSE 改为对所有缺失点合并计算平方误差再开方，原先是逐窗口 RMSE 的均值，
因此新旧 JSON 的 RMSE **不能直接比较**。新结果标记为 `pooled_rmse_v2`。

本机微基准可运行 `python benchmark_training.py`，结果写入 `results/benchmark/timings.json`。
它测量合成窗口的训练吞吐，不证明真实数据指标改善。BF16 用法参考
[PyTorch AMP 文档](https://docs.pytorch.org/docs/stable/amp.html)，快速采样参考
[DDIM 原论文](https://arxiv.org/abs/2010.02502)。

以下保留旧数据集与论文实现的使用说明；默认训练现已启用上述验证与运行时改进。

```bash
cd experiments/CEAJ

# 单数据集训练+评估（默认 D1，自动套用调参默认表 MainCondition.TUNED：canonical
# new-data 路径 + 100m 掩膜 + 训练预算/权重等；比例 0.2/0.5/0.8，R=5 次采样重复）
python MainCondition.py --state all

# D2（海洋）
python MainCondition.py --dataset_type 2 --state all

# 仅评估已有权重
python MainCondition.py --state eval --tag full

# 完整实验矩阵（含消融），并汇总 results/summary.csv
python run_experiments.py --datasets 1,2 --ablations full,nogeo,nokin,nocog,nomap,nomstg,noproj

# 冒烟验证（8 epoch）
python run_experiments.py --datasets 1 --ablations full --quick

# 单元测试（论文公式的解析恒等式 + 端到端微型管线）
python -m pytest tests/ -q --basetemp=./.pytest_tmp
```

首次运行会从水陆掩膜构建米制 SDF 并缓存到 `cache/sdf_d{1,2}.npz`（约 1 分钟）。

## 论文理论 → 代码映射

| 论文位置 | 公式/机制 | 代码 |
|---|---|---|
| §2.1 | 状态 x=[λ,φ,sinψ,cosψ,v]，掩膜 M/R，Y=M⊙X₀ | `ais_dataset.py: _phys_matrix/encode/centered_gap` |
| §2.2 | Z_t=R⊙(√ᾱ_t X₀+√(1−ᾱ_t)ε)（仅缺失区加噪） | `DiffusionCondition.py: GADDiffTrainer.forward` |
| §2.2 | U_t=Concat(Y,M,Z_t)（15 通道） | `GADDiffTrainer.forward` |
| §2.2 | A_loc：以 (p_a+p_b)/2 为中心、固定物理边长 ℓ 的方形窗口；E_φ 二维卷积编码；g 与扩散步嵌入合并注入各层 | `land_mask_utils.py: sample_local_window`；`Unet1D.py: MapEncoder/cond_fuse` |
| §2.2 | 多尺度时序门控 B_n=Conv1D_kn(F)，G=Sigmoid(1×1)，F'=F+G⊙Conv1×1_v(Concat) | `Unet1D.py: MultiScaleTemporalGate`（瓶颈层） |
| §2.2 | L_miss=1/(5K)‖R⊙(ε−ε̂)‖²_F | `GADDiffTrainer.forward`（逐窗 1/(5K) 归一） |
| §2.2 | X̂₀=Y+R⊙(Z_t−√(1−ᾱ_t)ε̂)/√ᾱ_t | `GADDiffTrainer.forward / GADDiffSampler.forward` |
| §2.3 | w_t=ᾱ_t 有界权重 | 同上（`ab_t` 逐样本提取） |
| §2.3 | SDF：水正陆负、双线性插值 d̃、图外=最近点场值−到域距离 | `sdf_utils.py: SDFField.query_torch/query_np` |
| §2.3 | L_geo=w_t/K Σ([τ−d̃]₊/d0)² | `GADDiffTrainer.forward`（geo 分支） |
| §2.3 | 梯形运动学残差 e_i=p̂_{i+1}−p̂_i−Δt/2(v̂_i û_i+v̂_{i+1}û_{i+1})，S={a..b−1} | `GADDiffTrainer.forward`（kin 分支，米制） |
| §2.3 | L_cog=w_t/|S| Σ‖û_{i+1}−û_i‖²（单位向量差分，天然周期性） | `GADDiffTrainer.forward`（cog 分支） |
| §2.3 | 一次性校准 λ_k=min{λ_max, κ_k Ḡ_miss/(Ḡ_k+ε_g)} | `TrainCondition.py: calibrate_lambdas`（预热后固定） |
| §2.4 | P_τ：水域且 d̃≥τ 保留，否则最近合格栅格中心 Q_τ | `land_mask_utils.py: project_positions` |
| §2.4 | t_proj 阈值（噪声调度确定），t≤t_proj 施加投影 | `DiffusionCondition.py: compute_t_proj` |
| §2.4 | DDPM 后验 X̃₀-form 更新；Z_T=R⊙ε；t=1 时 Z₀=R⊙X̃₀(1) | `GADDiffSampler.forward` |
| §3.1 | 指标：经纬度/Haversine MAE+RMSE、LFR、SOG MAE+RMSE(kn)、COG MAE+RMSE(周期)、运动学一致性(梯形残差 m) | `TrainCondition.py: compute_metrics`（仅缺失区；所有方法统一 mean±std：GADiff 取 R 次采样重复的 std，CSI 确定性 std≡0） |
| §3.1 | 对比方法 CSI（三次样条） | `TrainCondition.py: csi_complete`（同一缺口与评估管线） |

## 参数核定（论文未指定处的取值与依据）

| 参数 | 取值 | 依据 |
|---|---|---|
| 噪声调度 | cosine（s=0.008），T=100 | 论文要求 ᾱ_T"足够小"：cosine 下 ᾱ_T≈2.4e−7；线性(1e-4→0.028)@T=100 时 ᾱ_T≈0.25 不满足，且 Z_T=R⊙ε 纯噪声初始化要求 ᾱ_T≈0 |
| t_proj | max{t: ᾱ_t≥0.5}=49 | "阈值由噪声调度确定"：ᾱ=0.5 处重建误差放大系数 √(1−ᾱ)/ᾱ≈√2 为 O(1)，更早施加投影会过度干扰反向方向 |
| τ（岸线缓冲） | 200 m | ≥两个数据集的栅格边长（D1≈171 m，D2≈122 m），与 LFR 粒度一致的航行裕量 |
| d0（参考长度） | √(cell_lon×cell_lat) 米 | 论文"取栅格边长"；两方向格距略非正方形取几何平均 |
| ℓ（局部窗口边长） | 1.5×p99(\|p_b−p_a\|@0.8，训练集)，取整到 10 km | 论文"覆盖最大缺口时长下的可达范围"；数据驱动（D1≈1240 km，D2 自动计算） |
| A_loc 栅格 | 192×192 | 固定 h×w 保证"样本间一致的空间分辨率" |
| MSTG 核 | k=(3,5,9) | 瓶颈长度 L/4=15；分别对应局部机动/短期波动/近全局航线趋势 |
| κ_geo/κ_kin/κ_cog | 0.1 / 0.1 / 0.02 | 论文"航向平滑取较小 κ"；其余辅助目标梯度为主损失的 10% |
| λ_max, ε_g | 1.0, 1e-8 | 论文公式上界与防零常数 |
| 训练缺口 | 比率 U[0.2,0.8]、居中、抖动 ±2 | 单模型覆盖论文三个评估比例；抖动防固定位置过拟合，仍保持"中部"特征 |
| 优化 | AdamW lr=5e-4, wd=1e-4, batch=32, 800 epoch, multistep(75%/90%, γ=0.1), clip=1.0 | 小数据集（540/284 窗）宜小批量长训练；扩散模型常用 AdamW 区间 |
| 验证/选点 | 10% 按 MMSI 哈希留出，默认按位置/落陆率优先的验证指标存最优 EMA | `--selection noise` 可改用固定噪声的 val L_miss |
| 评估重复 | R=5（种子 1000+r），报告 mean±std | 概率生成模型的常规方差报告 |
| X̂₀ 截断 | clamp 到 [0,1]（MinMax 域） | 高噪声步 x0 估计发散的标准稳定化；与最终输出域一致 |

## 实现说明（工程近似，均已在代码注释标注）

1. **Q_τ 索引规模**：7200² 掩膜含 9M–44M 水域格，无法全部入 KD-tree。索引保留
   距岸 ≤2 km 的全部合格格 + 深水区按 stride 6 抽样；任意查询返回的候选至多比
   精确 argmin 远 ~stride/2 格（格级精度本身即投影粒度）。
2. **Ḡ 统计**：校准时对 4 项损失分别 backward，累计全局梯度范数（保留 w_t、
   不含 λ），均值后代入论文公式。λ 数值很小是 d0 归一化下辅助损失量级大所致，
   λ·L 的实际贡献与主损失同量级（公式自平衡）。
3. **时间重采样**：论文 §3.1 预处理含"时间重采样"；本代码逐窗等时插值到 60 点
   （线性，COG 经 unwrap），Δt=span/59 逐窗已知，与运动学残差的 Δt_i 定义一致。
4. **LSTM/CSDI/TrajDiff 对比**：沿用 `experiments/baselines/` 既有实现，需以相同
   缺口构造接入本评估管线（`compute_metrics` 可直接复用）；本目录内置 CSI 供参照。

## 目录结构

```
CEAJ/
├── MainCondition.py            # 入口：train / eval / all
├── args.py                     # 全部超参数（含上文核定依据）
├── ais_dataset.py              # CSV 加载、等时重采样、5 维编码、缺口构造
├── sdf_utils.py                # 米制 SDF、双线性 d̃、图外扩展（§2.3）
├── land_mask_utils.py          # GeoContext：A_loc / Q_τ / P_τ（§2.2/2.4）
├── run_experiments.py          # 实验矩阵 + 汇总 summary.csv
├── DiffusionFreeGuidence/
│   ├── Unet1D.py               # ε_θ：U-Net + E_φ + 多尺度时序门控
│   ├── DiffusionCondition.py   # Trainer（L_miss+w_t·辅助）/ Sampler（X̃₀ 投影后验）
│   └── TrainCondition.py       # 训练循环、一次性校准、评估、CSI
├── tests/test_core.py          # 12 项单元测试
├── cache/                      # SDF 缓存（自动生成）
├── weights/                    # 检查点
└── results/                    # 评估 JSON / summary.csv
```
