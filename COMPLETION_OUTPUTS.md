# 地图网格、最终点投影与逐轨迹记录

## 本次行为

- D1 默认 `map_grid=192`，D2 仍为 192；`run_ablation_r08.py` 同步使用 192。
- `evaluate()` 使用本次运行的 `map_grid`，不再由旧 checkpoint 的 96 覆盖。
  MapEncoder 的自适应池化允许加载旧权重后使用 192 网格，但这不等于已经在
  192 网格上训练过；完整训练效果仍需重新训练验证。显式 `--map_grid 96`
  可以保留旧地图输入尺寸。显式配置 JSON 中的 `map_grid` 也继续有效。
- `--eval_protocol raw` 时，在插值回原始时间戳之后，对最终缺失点再次做水域投影，
  使用 sampler 的 `tau_m`（由 checkpoint 配置恢复，现有模型为 200 m）。
  真实观测、航速、航向不修改；所有指标使用投影后的同一份轨迹。
- `--use_proj 0` 同时关闭采样投影和最终原始点投影，保留无投影消融语义。
- 不增加连线穿陆检测、线段约束或平滑处理。
- 每次正式评估自动保存所有测试窗口、所有缺失率、所有采样重复的 GADiff 补全结果。
  不在训练验证阶段重复输出文件，不改变验证选模协议。

## 文件位置

路径位于本次 `--out_dir` 下：

```text
completions_d1_<tag>/
  grid/
    r0.2_rep000.jsonl
    r0.2_rep001.jsonl
    ...
  raw/                         # 仅 --eval_protocol raw 时生成
    r0.2_rep000.jsonl
    ...
    r0.8_rep004.jsonl
```

一个文件对应一种协议、一个缺失率、一次采样；**每行是一条完整轨迹窗口**，
不是均值轨迹。`rep000` 对应采样种子 1000。原始协议仍会同时输出原有 grid
评估及其记录，两种协议的条件和预测独立，不应当作同一次预测的处理前后对照。

各比例评估 JSON 的 `trajectory_files.grid/raw` 列出记录文件路径，均相对于
`out_dir`。总评估 JSON 额外记录实际地图网格、checkpoint 原地图网格、
投影设置和输出版本。批量脚本也检查逐轨迹记录文件存在后才将评估标记为完成。

文件以 UTF-8 JSONL 写入，每个采样重复完整完成后才发布正式文件。
同一 `out_dir/tag/ratio/repeat` 重跑会覆盖对应记录；比较版本请使用不同 tag 或输出目录。

## 每条记录

| 字段 | 含义 |
|---|---|
| `dataset_type/tag/protocol/missing_ratio` | 数据集、运行标签、grid/raw 和缺失率 |
| `window_id/mmsi/source_path/window_index` | 原窗口标识、船舶、源文件和本次测试顺序 |
| `repeat/sampling_seed/model_path` | 采样重复、随机种子和权重路径 |
| `repeat_seed` | 1000+repeat 的重复标签；raw 集成的真实 sampling_seed 为 1000+repeat×K |
| `map_grid/land_mask_path/tau_m/use_proj` | 实际地图和投影配置 |
| `sampler/sampling_steps/repaint_loops/repaint_jump/eval_batch` | 推理配置 |
| `time_s/time_basis/point_index` | 时间坐标、时间基准和窗口内点序号 |
| `missing_mask` | `true` 表示待补全点，`false` 表示观测点 |
| `true` | 完整真值 `lon/lat/sog/cog` 数组；仅用于记录和评分 |
| `pred` | 完整最终补全轨迹，与评分使用的数组一致 |
| `metrics` | 该窗口缺失区的全部现有评估指标 |
| `point_haversine_error_m/point_on_land` | 各点位置误差（米）与落陆标记 |
| `before_final_projection` | raw 独有：最终投影前的完整经纬度数组 |
| `point_on_land_before_final_projection` | raw 独有：最终投影前各点落陆标记 |
| `final_projection_distance_m` | raw 独有：最终投影的逐点位移（米），观测点为 0 |
| `final_projection_count` | 本窗口末次投影修正的缺失点数量，不含采样内部投影 |

经纬度单位为度、航速为节、航向为度、LFR 为 0–1 比例。逐点数组包含观测点，
分析缺失区时应使用 `missing_mask`。原始时间戳采用加载器的时间解析方式，记录为
自 epoch 起的秒；grid 时间为相同起止时刻上的均匀网格。若合成窗口没有原始时间，
使用相对秒并在 `time_basis` 标识。grid 真值沿用实际评分的归一化往返结果。

读取示例（分析时手动执行）：

```python
import json
from pathlib import Path

path = Path('results/completions_d1_my_run/raw/r0.5_rep000.jsonl')
with path.open(encoding='utf-8') as f:
    for line in f:
        record = json.loads(line)
        print(record['window_id'], record['metrics']['hav_mae_m'],
              record['metrics']['lfr'], record['final_projection_count'])
```

手动调用 MainCondition 时，809/425 的评估请显式指定对应数据路径、权重和
`--train_data_mode sampled --eval_protocol raw`。当前 `run_ablation_r08.py` 已固定使用
`data/processed-attrs` 的 809/425、80% 缺失、raw 协议，并复用已有主表 Full 结果。
其总表分别用 `grid_sampling_seeds`、`raw_sampling_seeds` 记录真实起始种子；旧字段
`sampling_seeds` 保留重复标签以兼容既有汇总。历史源文件不修改，导入副本另记来源。

批量消融会核对源码指纹；如果旧输出目录已有 manifest，修改代码后应使用新的
`--out-dir`，当前默认是 `results/ablation_r08_pattrs_v2`，不能混入旧实验。

## processed-attrs 批量入口兼容性

在 `experiments` 目录执行原命令即可：

```powershell
python run_processed_attrs_all.py --only ceaj_d1 ceaj_d2 --force
```

该入口只启动两个 CEAJ 任务，从头训练并评估；沿用 809/425 的 sampled 数据、
三个缺失率、5 次采样，以及原有 D1 dim=128/RePaint=4/jump=15 和 D2 配置。
命令现在显式传递 `--map_grid 192 --use_proj 1 --eval_protocol raw`，
因此会调用修改后的最终原始点投影及逐轨迹记录。

除了 CEAJ 内的原始输出，每个数据集的 30 个 JSONL 文件（grid/raw × 三比例 × 五次采样）
都会自动复制到：

```text
data/processed-attrs/results/CEAJ/results/
  completions_d1_pattrs_final/grid/...
  completions_d1_pattrs_final/raw/...
  completions_d2_pattrs_final/grid/...
  completions_d2_pattrs_final/raw/...
```

不需要 `--with-trajectories`。汇总表继续读取 `gadiff_raw_mean/std`，字段保持兼容，
这些数值现在基于最终投影后的坐标。`--force` 会覆盖同名训练、评估及记录文件；
本次调用未完成时，不会仅凭旧汇总文件仍存在就报告成功。没有 `--force` 时，
仅有旧指标而缺少新协议元数据或任一逐轨迹文件，也不会判定为已完成。

本次仅执行命令预览、参数解析及合成回归检查；未运行实际训练或模型推理。
