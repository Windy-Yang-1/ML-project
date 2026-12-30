# 基于 ReChorus 的双向多阶相似度推荐复现

本项目复现论文 *Revisiting Collaborative Filtering by Unleashing the Power of Similarity*（SIGIR 2026，DOI：10.1145/3805712.3809606）中的多跳、多集合相似度建模思路，在 ReChorus 中实现 `BidirectionalJaccard`，并与 POP、BPRMF、LightGCN 比较。

实验包括 Amazon Grocery 和 MovieLens-1M 上的主结果、消融、平局处理和用户聚类统计分析，以及全库排序和论文同源 Gowalla 数据上的一阶 Jaccard 基线核验。主体实验使用课程数据，部分训练配置与论文不同，因此这里区分方法实现、课程数据上的效果和原文数值复现。

仓库地址：https://github.com/Windy-Yang-1/ML-project

仓库提供模型代码、运行入口、测试、分析脚本、图表和实验结果汇总。课程报告单独提交，不放入仓库；原始数据、训练权重、缓存和逐候选预测也不随仓库发布。

## 方法与实现

模型以训练交互构造用户—商品二部图，沿以下步骤计算推荐分数：

1. **构造多跳邻域。** 一跳表示直接交互，增加跳数后可利用间接连接关系。
2. **计算多集合相似度。** 在商品侧，将候选商品与用户历史商品组合；在用户侧，将目标用户与候选商品的交互用户组合，计算广义 Jaccard 相似度。
3. **用 MinHash 估计组合均值。** 通过签名匹配计数和递推乘积计算特征，避免逐个枚举全部集合组合。支持仿射模哈希和显式随机排列两种签名构造。
4. **学习排序分数。** 将两侧、各跳数及路数的结构特征与用户嵌入拼接，经 MLP 输出分数，以 BPR 损失训练。

两侧都启用时，结构特征维数为 `2 × L × (P - 1)`。主配置取 `L=2、P=2`，得到四维结构特征，再拼接64维用户嵌入；MLP隐藏层为64、32。

训练特征使用删去当前正例边后的图，正、负候选共享同一删边图。验证和测试只使用训练图。实现同时支持批量特征计算、紧凑签名存储，以及关闭训练负例特征缓存；相应的一致性由测试检查。

## 目录结构

```text
run_experiment.py                         固定配置实验入口
requirements.txt                          实验依赖
src/main.py                               ReChorus 主程序
src/models/general/BidirectionalJaccard.py 本项目模型
src/models/general/BPRMF.py               矩阵分解基线
src/models/general/LightGCN.py             图协同过滤基线
src/models/general/POP.py                  流行度基线
src/helpers/BaseRunner.py                  训练、验证、选权重和断点保存
analysis/fast_evaluation.py                批量相似度特征计算
analysis/full_catalog_features.py          全库打分的签名索引
analysis/tie_aware_eval.py                 已保存权重的三种平局口径重评
review/full_catalog_eval.py                全库排序评测
review/original_gowalla_baseline.py         同源 Gowalla 一阶基线核验
review/resume_saved_run.py                 磁盘断点恢复
review/reevaluation/                       主实验重新评估结果
review/deadline/summary.json               补充实验结果汇总
data/MovieLens_1M/preprocess_movielens_topk.py  MovieLens 预处理
tests/                                    模型、评测与恢复测试
figures/                                  实验图表
docs/                                     ReChorus 上游使用文档
```

`runs/` 在运行时创建，用来存放本次实验的配置、日志和权重，不纳入版本控制。

## 环境安装

现有实验使用 Windows、Python 3.11.5 和 CPU 版 PyTorch。具体版本固定在 `requirements.txt`；首次运行建议使用独立虚拟环境。

在 PowerShell 中执行：

```powershell
git clone https://github.com/Windy-Yang-1/ML-project.git
Set-Location -LiteralPath .\ML-project
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
```

后面的命令都从仓库根目录执行，`$py` 为虚拟环境中的 Python。重新打开 PowerShell 后，可再次运行 `$py = (Resolve-Path .\.venv\Scripts\python.exe).Path`。

运行入口默认使用 CPU，设置 `num_workers=0`，并限制底层计算线程。切换 GPU 或修改线程数时，需要相应修改入口配置；已有计时结果来自原 CPU 环境，不能直接沿用。

## 数据准备

### 文件位置和格式

运行前，将课程提供的预处理数据，或完整实验备份中的对应文件，放入：

```text
data/
├── Grocery_and_Gourmet_Food/
│   ├── train.csv
│   ├── dev.csv
│   └── test.csv
└── ML_1MTOPK/
    ├── train.csv
    ├── dev.csv
    └── test.csv
```

虽然扩展名为 `.csv`，文件实际使用**制表符**分隔，并包含表头。

| 文件 | 必需列 | 说明 |
|---|---|---|
| `train.csv` | `user_id, item_id, time` | 正反馈训练交互 |
| `dev.csv` | 上述三列及 `neg_items` | 验证正例及对应负例列表 |
| `test.csv` | 上述三列及 `neg_items` | 测试正例及对应负例列表 |

ID 从1开始，0用于填充。`neg_items` 是可解析的整数列表，每条记录包含99个负例。数据格式的更多说明见 [data/README.md](data/README.md)。

用于核对的主要统计如下：

| 数据 | 训练用户 | 训练商品 | 训练交互 | 验证记录 | 测试记录 / 用户 |
|---|---:|---:|---:|---:|---:|
| Amazon Grocery | 14,681 | 8,687 | 121,892 | 14,681 | 14,681 / 14,681 |
| MovieLens-1M | 6,032 | 3,125 | 568,731 | 2,589 | 2,877 / 226 |

Grocery 在全部划分中涉及8,713个商品，上表商品数仅统计训练交互中出现的商品。详细统计和文件摘要见 `review/material_audit.json`。要与已有实验比较，不能只检查文件名，还要核对划分、候选列表和文件摘要。

### 数据来源与预处理

Grocery 使用 ReChorus 对应的预处理数据。可从课程数据或 [ReChorus 上游项目](https://github.com/THUwangcy/ReChorus) 的数据目录取得；如果自行从 Amazon 原始评论重建，需要另外对齐过滤、ID映射、划分和负例采样，不能假定结果相同。

MovieLens 使用 [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) 原始数据。若需要重新预处理，将 `ratings.dat`、`movies.dat` 放入下面的目录：

```text
data/MovieLens_1M/ml-1m/ml-1m/ratings.dat
data/MovieLens_1M/ml-1m/ml-1m/movies.dat
```

然后执行：

```powershell
& $py data/MovieLens_1M/preprocess_movielens_topk.py
```

脚本以评分不低于4分定义正反馈，执行正例5-core过滤，再按全局时间窗口划分。窗口比例不等于交互条数比例，也不是每位用户分别留出数据。重新生成前应先备份已有数据，避免覆盖正在使用的划分。

首次加载数据会生成 `BaseReader.pkl`。更换 CSV 后应删除相应数据目录中的旧缓存，再重新加载；只替换 CSV 而保留旧缓存，可能仍读到旧划分。底层 `src/main.py` 支持 `--regenerate 1`，但 `run_experiment.py` 不转发这个参数。

## 训练与对照实验

### 主模型

先用 `--dry_run` 检查配置。该选项只显示底层命令，不开始训练：

```powershell
& $py run_experiment.py --dataset Grocery_and_Gourmet_Food --epochs 3 --seed 0 --dry_run
```

主模型的运行示例：

```powershell
& $py run_experiment.py --dataset Grocery_and_Gourmet_Food --epochs 3 --seed 0 --run_id grocery_bj_s0
& $py run_experiment.py --dataset ML_1MTOPK --epochs 3 --seed 1 --run_id ml1m_bj_s1
```

固定 `--run_id` 便于查找输出。若同名目录已经存在，入口会报错，以避免覆盖；再次运行时换一个名称，或不指定此参数，让入口使用时间戳命名。

主配置参数如下，表中默认值指 `run_experiment.py`，不是底层模型类的默认值。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--model` | `BidirectionalJaccard` | 模型名称 |
| `--dataset` | `Grocery_and_Gourmet_Food` | 数据目录名称 |
| `--seed` | `0` | 训练随机种子 |
| `--epochs` | `3` | 最多训练轮数 |
| `--hop` | `2` | 最大邻域跳数 L |
| `--way` | `2` | 最大集合路数 P |
| `--signature` | `128` | 签名长度 K |
| `--hash_family` | `affine` | `affine` 或 `permutation` |
| `--emb_size` | `64` | 用户嵌入维数 |
| `--batch_size` | `256` | 训练批大小 |
| `--lr` | BJ为0.0001，其余模型为0.001 | 学习率 |
| `--main_metric` | `NDCG@5` | 验证集选权重指标 |
| `--early_stop` | `3` | 提前停止参数，0表示关闭 |
| `--compact_signatures` | `0` | 1表示使用紧凑签名存储 |
| `--cache_training_negatives` | `0` | 是否缓存训练负例特征 |
| `--train_seconds` | `0` | 训练时间上限，0表示不限制 |
| `--selection_mode` | `validation` | 验证集选择或固定最后一轮 |
| `--final_test_evaluation` | `1` | 训练结束后是否评测测试集 |

### 同类别基线

以下命令对应已有基线的训练轮数；它们用于重现所运行的配置，不代表各模型的最佳调参结果。

```powershell
& $py run_experiment.py --model BPRMF --dataset Grocery_and_Gourmet_Food --epochs 70
& $py run_experiment.py --model BPRMF --dataset ML_1MTOPK --epochs 20
& $py run_experiment.py --model LightGCN --dataset Grocery_and_Gourmet_Food --epochs 5
& $py run_experiment.py --model LightGCN --dataset ML_1MTOPK --epochs 5
& $py run_experiment.py --model POP --dataset Grocery_and_Gourmet_Food
& $py run_experiment.py --model POP --dataset ML_1MTOPK
```

POP按训练交互的商品流行度打分，不训练可学习参数。主模型的一跳对照可将 `--hop` 设为1；扩大组合阶数或签名长度可分别使用 `--way 3`、`--signature 256`。

### 补充配置

补充实验使用8维用户嵌入、学习率0.01、batch 64、固定六轮上限，按验证集 NDCG@20 选权重。两跳三路、显式随机排列的示例为：

```powershell
& $py run_experiment.py --dataset Grocery_and_Gourmet_Food --emb_size 8 --lr 0.01 --batch_size 64 --epochs 6 --early_stop 0 --main_metric NDCG@20 --hop 2 --way 3 --signature 256 --hash_family permutation
```

将 `--hash_family` 改成 `affine` 可运行对应的仿射哈希配置。补充实验只对齐了部分论文参数，数据、网络细节及训练边处理仍沿用本项目，不能据此称为完整的原始设置复现。

### 输出文件

```text
runs/运行名称/
├── best.pt                验证集选出的模型权重
├── best.pt.json           参数、命令、依赖版本、数据及源码摘要
├── train.log              训练、验证和最终测试日志
└── resume/
    └── state.pt           最近完成轮次的完整训练状态
```

入口默认关闭训练前测试和训练中测试，最终测试在选定权重后进行。需要区分的是，早期历史超参数探索参考过测试指标，因此现有测试集不是完全未触碰的最终检验集。

## 评测口径

### 抽样候选排序

每条验证或测试记录包含一个正例和99个负例，共100个候选，计算 HR@K 和 NDCG@K。Grocery 的原始候选中存在重复负例，现有实验沿用原列表，没有在评测前去重。

同分会影响排名，尤其是相似度较粗或零重叠较多时。因此重评同时保存三种口径：

| 口径 | 含义 |
|---|---|
| `pessimistic` | 将与正例同分的其他候选都排在正例之前，与 ReChorus 训练日志口径一致 |
| `expected` | 在同分组内均匀随机排序，计算指标期望 |
| `optimistic` | 将正例放在同分组最前 |

主结果使用 `expected`。补充训练日志中的指标使用 `pessimistic`，二者不能直接混合比较。同分按当前单精度输出的精确相等判断。

已有权重可以重新打分，例如：

```powershell
& $py analysis/tie_aware_eval.py --checkpoint runs/ml1m_bj_s1/best.pt --tag ml1m_check --output_dir review/manual_check
```

需要同时保留 `best.pt.json`，脚本据此重建模型参数。输出包括逐候选预测 `.npy` 和包含三种平局指标的 JSON。上面的权重路径来自前面的训练示例；新克隆的仓库中没有预训练权重。

### 全库排序

全库评测对全部商品打分，排除训练和验证正例以及填充ID，保留测试正例。每位用户计算 Recall@20/40、NDCG@20/40，最后对用户等权平均，并对精确平局取随机排序期望。

```powershell
& $py review/full_catalog_eval.py --dataset ML_1MTOPK --checkpoint runs/ml1m_bj_s1/best.pt --tag ml1m_check
& $py review/full_catalog_eval.py --dataset Grocery_and_Gourmet_Food --model Jaccard --tag exact_jaccard_check
```

MovieLens 默认评估全部226位测试用户；Grocery 默认使用固定随机种子20261230选出的512位测试用户，先冻结用户集合再打分。该 Grocery 结果覆盖完整商品库，但只覆盖部分测试用户。`--all_users` 可扩大到全部测试用户，也会增加计算量；`--eval_seconds` 可设评测时间上限，超时不输出完整结果。

### 用户聚类统计分析

MovieLens 的2,877条测试记录来自226位用户，不能把所有记录当成独立样本。`review/cluster_bootstrap.json` 保存5,000次配对用户聚类 bootstrap 的结果：同次采样为两个模型选择相同用户，保留该用户的全部记录，再比较指标。区间只反映固定权重、固定候选下的用户采样不确定性，不包含重新训练或重采候选的波动。

## 已有结果

以下为相同数据划分和候选列表下的期望指标。BJ为本项目的双向 Jaccard 模型；Amazon列出seed 0，MovieLens列出可加载重评的seed 1。

| 数据 | 模型 | HR@5 | NDCG@5 |
|---|---|---:|---:|
| Grocery | POP | 0.2051 | 0.1293 |
| Grocery | BPRMF | 0.3569 | 0.2490 |
| Grocery | LightGCN | 0.3263 | 0.2218 |
| Grocery | BJ一跳 | 0.2910 | 0.1960 |
| Grocery | BJ两跳 | 0.3254 | 0.2172 |
| MovieLens-1M | POP | 0.3352 | 0.2267 |
| MovieLens-1M | BPRMF | 0.3525 | 0.2389 |
| MovieLens-1M | LightGCN | 0.3584 | 0.2427 |
| MovieLens-1M | BJ一跳 | 0.3233 | 0.2160 |
| MovieLens-1M | BJ两跳 | 0.3351 | 0.2255 |

抽样候选下，多跳相对一跳有所提升，但没有普遍超过 BPRMF 和 LightGCN。Grocery 的全库子样本实验中，这一优势没有稳定保持。因此不能将抽样排序增益直接推及全库任务，也没有证据宣称本项目达到原论文扩展模型的完整性能结论。

结果文件的用途如下：

| 文件 | 内容 |
|---|---|
| `review/reevaluation/metrics_*.json` | 主实验及消融的三种平局指标 |
| `review/cluster_bootstrap.json` | 用户聚类置信区间和敏感性分析 |
| `review/material_audit.json` | 数据规模、重复负例、正例交叠检查和文件摘要 |
| `review/benchmark_checked.json` | MinHash近似误差及重复计时 |
| `review/deadline/summary.json` | 三组完成的补充训练、全库排序与同源数据基线结果 |
| `review/deadline/original_gowalla_sources.json` | Gowalla来源与文件摘要 |
| `experiment_results.csv` | 历史运行记录，不能直接替代统一口径的重评指标 |

### 同源 Gowalla 一阶基线

`review/original_gowalla_baseline.py` 使用论文引用的 [BIGCF 公开划分](https://github.com/BlueGhostYi/BIGCF/tree/main/data/gowalla)，核对数据规模及训练/测试交叠，再计算精确一阶商品 Jaccard 的全库排序：

```powershell
& $py review/original_gowalla_baseline.py
```

该命令会下载数据并进行计算，不是单纯读取现成结果。已有核验覆盖全部38,234位有测试正例的用户，Recall@20为0.1993、NDCG@20为0.1172；论文一阶基线分别为0.1930、0.1135。数值接近支持基线实现的合理性，但不证明评测细节完全一致，也不代表已复现扩展模型。

## 检查实现

以下测试不需要准备完整训练数据，也不会运行大规模训练：

```powershell
& $py -m unittest discover -s tests -v
```

当前有14项检查，覆盖训练边排除与重建图对照、候选顺序打乱、逐候选与批量特征一致性、显式排列、紧凑签名、精确Jaccard、全库签名索引、平局指标、负例缓存开关，以及训练截止和完整磁盘断点恢复。断点检查还比较恢复后的下一步梯度更新，而不只是确认权重能加载。

## 中断与恢复

新训练每完成一轮保存 `resume/state.pt`，包含模型、Adam、Python/NumPy/PyTorch随机数状态和最佳权重快照。可以先预览恢复命令，再继续运行：

```powershell
& $py review/resume_saved_run.py --run runs/ml1m_bj_s1 --dry_run
& $py review/resume_saved_run.py --run runs/ml1m_bj_s1 --epochs 6
```

`--epochs 6` 表示将总训练上限设为六轮。恢复脚本会核对数据摘要；只有 `best.pt` 而没有完整 `state.pt` 时，不能恢复Adam和随机数状态。训练中途退出时，以最后一个完整保存的轮次为准，当前轮尚未保存的批次需要重算。

`review/resume_deadline.py` 和 `review/暂停与恢复说明.md` 用于特定本地暂停任务的过程记录，不适合作为新克隆仓库的通用恢复入口。普通训练使用上面的 `resume_saved_run.py`。

## 常见问题

**提示找不到CSV。** 检查当前目录是否为仓库根目录，以及数据目录名称、三个划分文件是否齐全。仓库只提供代码，不附数据CSV。

**更换数据后结果没有变化。** 检查是否仍在读取旧 `BaseReader.pkl`，以及权重配置中的数据摘要是否与现有文件一致。

**日志指标与JSON表格不一样。** 先核对是否比较了 `pessimistic` 与 `expected`，再核对种子、权重、候选列表及重评环境。

**换了权重名称后无法加载。** 同时移动对应 `.pt.json` 配置文件。单独的短名称权重通常不包含足够的结构信息。

**内存占用较高。** 可尝试 `--compact_signatures 1`，并保持 `--cache_training_negatives 0`。跳数、签名长度、邻域规模和训练边更新都会影响内存；这些选项不保证消除所有内存压力。

**是否严格复现了论文全部结果。** 没有。主体数据、候选范围和部分训练细节有差异；补充实验只覆盖部分参数对齐和同源数据基线。应分别理解这些实验的适用范围。

## 上游项目与许可

本项目基于 [THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)。上游代码保留 MIT 许可证，见 [LICENSE](LICENSE)；上游介绍保存在 [docs/README_UPSTREAM.md](docs/README_UPSTREAM.md)。数据使用需遵守各数据集的原始许可与使用条款。
