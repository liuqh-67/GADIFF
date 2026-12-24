# GADiff 最终论文文稿集（paper_v4）

本文件夹汇集与最终论文直接相关的全部 MD 文稿与案例图件，均为真实运行结果（无编造数字），按论文阅读顺序编号。**各文件在原实验目录中的原件未改动**（本文件夹为汇总副本，原位置见文末映射）。

## 阅读顺序

| 序号 | 文件 | 内容 | 对应论文章节 |
|---|---|---|---|
| 01 | `01_摘要_引言_研究现状_结束语修订与案例分析.md` | 摘要替换稿；引言 3 处替换段；研究现状 2 处替换段；结束语 2 处联动修订；**新案例分析**（选取标准、表 7、图 2/3、分析文字） | 摘要、引言、第 1 节、第 4 节、3.5 节 |
| 02 | `02_方法与实验部分.md` | 方法 2.1–2.4（全部 LaTeX 公式）；实验 3.1–3.4：表 1–4（mean±std，GADiff 行＝pattrs_v4 五次采样重复，基线行＝论文原稿多种子）、表 5 消融、表 6 敏感性；3.5 指向 01 的案例 | 第 2 节、第 3 节 |
| 03 | `03_参数敏感性分析节选.md` | 敏感性分析的独立完整版（含 booktabs LaTeX 表与图注建议）；内容已并入 02 的 3.4 节，此为素材稿 | 3.4 节补充 |

`figures/`：案例图件（01 的第 E 节引用，相对路径已对齐）
- `case_global_w24.{png,pdf}` — 图 2 全局视图
- `case_zoom_w24.{png,pdf}` — 图 3 苏圣玛丽水道局部放大

`appendix_tables/`：论文各表的数据来源表（核对数字用）
- `final_perf_table_v4.md` — GADiff 全指标双口径主性能表（现行批次）
- `ablation_full_values_r08.md` — 表 5 消融来源（v11）
- `SENS_V4_SUMMARY.md` — 表 6 敏感性来源（sens_v4）

## 数字来源（全部真实运行）

- 表 1–4 GADiff 行：`results/pattrs_v4/eval_d{1,2}_pattrs_v4_r{0.2,0.5,0.8}.json`（5 次采样重复）
- 表 5：`results/ablation_v11_d1_ratio/`；表 6：`results/sens_v4/`
- 案例表 7 与图 2/3：`results/case_v4/`（161 窗全量排序选取 w24；基线为既有存档重算，未重跑）
- 基线行（表 1–4）：论文原稿数值原样保留（多种子 mean±std）

## 原件位置映射（未改动）

| 本文件夹副本 | 原件 |
|---|---|
| 01 | `results/case_v4/paper_front_case_v4.md` |
| 02 | `results/pattrs_v4/paper_sections_v4.md` |
| 03 | `results/sens_v4/paper_section_sensitivity.md` |
| figures/* | `results/case_v4/figures/*` |
| appendix_tables/* | `results/pattrs_v4/final_perf_table_v4.md`、`results/ablation_v11_d1_ratio/ablation_full_values_r08.md`、`results/sens_v4/SENS_V4_SUMMARY.md` |

## 待办提醒

1. 正文定稿时把 01 的替换段落逐处套入 Word 原稿（每段均标注了被替换的原句）；
2. 图 2/3 若期刊要求更高分辨率可由 `results/case_v4/make_case_figure.py final 24 -84.3 45.95 2.0` 重新导出（含 PDF 矢量版）；
3. 英文摘要（期刊要求中英对照）尚未撰写，需要时可在 01 的 A 节基础上补。
