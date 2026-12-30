# 双向多阶相似度推荐复现

机器学习理论课期末大作业，第8组。

- 杨雯迪，24334153
- 陈诺瑶，24334015

论文：Mingyang Li et al. *Revisiting Collaborative Filtering by Unleashing the Power of Similarity*. SIGIR 2026. DOI: 10.1145/3805712.3809606。

本项目在 ReChorus 中实现多跳、多集合 Jaccard 相似度模型，使用 MinHash 估计组合相似度，再结合用户嵌入和 MLP 进行排序。主体实验采用 Amazon Grocery 和 MovieLens-1M，与 POP、BPRMF、LightGCN 比较。报告还包含消融实验、平局分析、全库排序，以及论文同源 Gowalla 数据上的一阶 Jaccard 基线核验。

报告正文见 [FINAL_REPORT.md](FINAL_REPORT.md)，PDF 见 [课程报告](output/pdf/课程大作业报告_第8组.pdf)。仓库地址：https://github.com/Windy-Yang-1/ML-project。

## 文件结构

```text
src/models/general/BidirectionalJaccard.py  模型实现
src/helpers/BaseRunner.py                 训练、选权重和评测
run_experiment.py                         实验入口
analysis/                                相似度计算与评测工具
review/                                  分析脚本、配置和结果汇总
tests/                                   实现与恢复功能测试
figures/                                 报告图表
FINAL_REPORT.md                           报告正文
```

ReChorus 上游代码保留 MIT 许可证，见 [LICENSE](LICENSE)。上游项目：https://github.com/THUwangcy/ReChorus。

## 环境

实验在 Windows、Python 3.11.5、CPU 版 PyTorch 上运行，依赖版本列在 `requirements.txt`。在仓库根目录用 PowerShell 执行：

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
```

下文命令中的 `$py` 指上述环境的 Python。如果使用已有环境，将它改为对应解释器路径即可。

## 数据准备

GitHub 和正式提交包包含代码、报告、图表及结果汇总，不包含数据 CSV、权重和逐候选预测。运行前需要把课程数据或单独实验备份中的 CSV 放入以下目录：

```text
data/Grocery_and_Gourmet_Food/train.csv
data/Grocery_and_Gourmet_Food/dev.csv
data/Grocery_and_Gourmet_Food/test.csv
data/ML_1MTOPK/train.csv
data/ML_1MTOPK/dev.csv
data/ML_1MTOPK/test.csv
```

CSV 使用制表符分隔，包含 `user_id`、`item_id`、`time`；验证和测试文件另有 `neg_items` 列，内容为负例ID列表。Reader 首次运行时会生成 `BaseReader.pkl` 缓存。更换数据后要删除相应缓存或在主程序中使用 `--regenerate 1`。

MovieLens 转换脚本位于 `data/MovieLens_1M/preprocess_movielens_topk.py`。若从原始数据处理，先将 `ratings.dat`、`movies.dat` 放入 `data/MovieLens_1M/ml-1m/ml-1m/`，再运行该脚本。预处理为评分不低于4分、正例5-core和全局时间窗口划分；与报告对照时应核对 `review/material_audit.json` 中的数据摘要。

## 运行实验

主配置为两跳、两路、签名128、用户嵌入64维、学习率0.0001、batch 256，最多训练三轮：

```powershell
& $py run_experiment.py --dataset Grocery_and_Gourmet_Food --epochs 3 --seed 0
& $py run_experiment.py --dataset ML_1MTOPK --epochs 3 --seed 0
```

一跳对照将 `--hop` 改为1。框架基线的命令如下：

```powershell
& $py run_experiment.py --dataset Grocery_and_Gourmet_Food --hop 1 --epochs 3
& $py run_experiment.py --model BPRMF --dataset Grocery_and_Gourmet_Food --epochs 70
& $py run_experiment.py --model BPRMF --dataset ML_1MTOPK --epochs 20
& $py run_experiment.py --model LightGCN --dataset Grocery_and_Gourmet_Food --epochs 5
& $py run_experiment.py --model LightGCN --dataset ML_1MTOPK --epochs 5
& $py run_experiment.py --model POP --dataset ML_1MTOPK
```

每次运行会新建 `runs/时间戳_模型/`，保存命令、配置、数据摘要、日志和最佳权重。主实验按验证集 NDCG@5 选权重，不在训练前或训练中查看测试指标。`--dry_run` 可查看将要执行的命令。

补充实验采用论文正文列出的8维嵌入、学习率0.01、batch 64、最多六轮，并固定按验证集 NDCG@20 选权重。例如显式随机排列版本：

```powershell
& $py run_experiment.py --dataset Grocery_and_Gourmet_Food --emb_size 8 --lr 0.01 --batch_size 64 --epochs 6 --early_stop 0 --main_metric NDCG@20 --hop 2 --way 3 --signature 256 --hash_family permutation
```

将 `--hash_family` 改为 `affine` 可运行仿射哈希版本。具体已完成配置和指标见 `review/deadline/summary.json`；未完成训练没有计入报告。

## 评测与结果

主实验每条记录包含一个正例和99个负例，共100个候选。Grocery 列表中有重复负例，实验沿用原列表。相同分数分别报告悲观、随机打破平局的期望、乐观三种口径；报告主表使用期望口径。MovieLens 测试记录来自226位用户，统计分析按用户聚类重采样。

全库排序对全部商品评分，排除训练及验证正例，以用户为单位计算 Recall 和 NDCG。Grocery 扩展模型使用预先固定的512位用户，MovieLens 使用全部226位测试用户。它们与抽样排序的结果分开报告。

| 结果内容 | 文件 |
|---|---|
| 主实验、消融的重新打分指标 | `review/reevaluation/metrics_*.json` |
| 用户聚类 bootstrap | `review/cluster_bootstrap.json` |
| 数据统计与文件摘要 | `review/material_audit.json` |
| MinHash 误差和重复计时 | `review/benchmark_checked.json` |
| 补充训练、全库排序和同源数据核验 | `review/deadline/summary.json` |

完整实验备份中有权重与预测数组。重评短名称权重时，需保留对应 `.pt.json` 配置：

```powershell
& $py analysis/tie_aware_eval.py --checkpoint review/checkpoints/ML_1MTOPK_seed1_ml1m.pt --tag check --output_dir review/manual_check
```

Gowalla 精确一阶基线的复验脚本会下载 BIGCF 公开划分，检查统计和训练/测试重叠，再进行全库排序：

```powershell
& $py review/original_gowalla_baseline.py
```

该实验只核验一阶基线。课程数据上的扩展模型结果、同源数据基线结果，都不能直接代替论文原始设置下的全部实验结论。

## 测试、恢复与报告生成

```powershell
& $py -m unittest discover -s tests -v
```

测试覆盖训练边排除、候选打乱、签名压缩、随机排列、批量特征、平局指标，以及磁盘断点中的模型、Adam和随机数状态恢复。

新训练每完成一轮保存 `runs/运行目录/resume/state.pt`。有完整断点时，可用 `review/resume_saved_run.py --run runs/运行目录` 继续；只有 `best.pt` 权重时不能精确恢复优化器状态。恢复说明见 `review/暂停与恢复说明.md`。

报告根据已保存的实验汇总生成，不需要重新训练：

```powershell
& $py -m pip install -r requirements-report.txt
& $py review/build_final_fast.py
& $py review/render_report.py
```

PDF 导出脚本使用 Windows 自带的宋体、黑体。其他系统需将 `review/render_report.py` 中字体路径改为本机可用的中文字体。
