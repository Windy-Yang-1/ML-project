# 相似度协同过滤课程大作业（复核版）

选题：**Revisiting Collaborative Filtering by Unleashing the Power of Similarity**，SIGIR 2026，DOI 10.1145/3805712.3809606。

第8组：杨雯迪（24334153）、陈诺瑶（24334015）。代码仓库：https://github.com/Windy-Yang-1/ML-project。原交接包保持不变；本目录在其副本上修复复现入口、复核数据与权重、补做实验和报告。

复现范围：本项目是按课程要求在 ReChorus 和课程数据上进行的核心方法适配复现。数据、部分参数与评测协议未完全对齐论文原实验，不作为原论文全部数值结果的严格复现实验。

## 先看这些文件

最终报告已补充三次完成的论文参数对齐训练、课程数据全库排序复验，以及论文引用来源的 Gowalla 精确一阶基线核验。尚未完成的训练不计入结果。证据汇总见 `review/deadline/summary.json`；最终报告重建入口为 `python review/build_final_fast.py`，随后执行 `python review/render_report.py`。

- `FINAL_REPORT.md`：可编辑报告，已按作业要求整理。
- `output/pdf/课程大作业报告_复核版.pdf`：排版后的报告预览。
- `review/复核说明.md`：修改内容、证据、遗留限制和提交前事项。
- `review/material_audit.json`：数据统计、负例检查、文件摘要及历史结果对应关系。
- `review/reevaluation/`：本次真实重新打分的指标与预测数组。
- `review/cluster_bootstrap.json`：按用户聚类的配对 bootstrap。
- `review/checkpoint_manifest.json`、`review/checkpoints/`：短文件名权重及配置，避免 Windows 长路径问题。
- `runs/`：本次新运行的独立目录，保存配置、命令、数据摘要、日志和最佳权重。

## 环境

本次在 Windows、Python 3.11.5、CPU PyTorch 环境验证。精确版本在 `requirements.txt` 与 `review/environment_freeze.txt`。旧依赖文件已修正，移除了不能作为 pip 包安装的 `python`、`cudatoolkit`、`pickle` 等项。旧版保留在归档中。

新机器安装（在项目根目录执行）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

当前电脑已在上一级大作业目录建立环境，本目录可直接使用 `..\.venv\Scripts\python.exe`。以下用 `python` 表示所选环境的解释器。生成 PDF 另装 `requirements-report.txt`。

## 数据与协议

完整提交包提供 `data/Grocery_and_Gourmet_Food/`、`data/ML_1MTOPK/` 的 CSV，可直接运行。GitHub 仓库提供源码、报告和结果汇总，不含数据 CSV、权重与逐候选预测；克隆后，请将课程数据或完整提交包中的对应 CSV 放入上述目录，再执行训练。MovieLens 原始数据不在交接包内，不要为运行现成实验重新执行旧预处理脚本。

每条评测记录是 **1 正例 + 99 负例 = 100 候选**。Grocery 候选负例允许重复；本次保持原列表。MovieLens 测试 2,877 条记录来自 226 位用户，新增统计分析按用户聚类重采样。Reader 缓存缺失时会从 CSV 自动重建；更换 CSV 后应删除对应 `BaseReader.pkl` 或使用主程序的 `--regenerate 1`。

## 新训练与基线

```powershell
python run_experiment.py --dataset Grocery_and_Gourmet_Food --epochs 3 --seed 0
python run_experiment.py --dataset ML_1MTOPK --epochs 3 --seed 0
python run_experiment.py --dataset Grocery_and_Gourmet_Food --hop 1 --epochs 3
python run_experiment.py --model BPRMF --dataset Grocery_and_Gourmet_Food --epochs 70
python run_experiment.py --model BPRMF --dataset ML_1MTOPK --epochs 20
python run_experiment.py --model LightGCN --dataset Grocery_and_Gourmet_Food --epochs 5
python run_experiment.py --model LightGCN --dataset ML_1MTOPK --epochs 5
python run_experiment.py --model POP --dataset ML_1MTOPK
```

每次新建 `runs/时间戳_模型/`，不会覆盖先前权重。显式按验证集 **NDCG@5** 选权重，训练前不打印测试集指标，训练中不按测试集选模型。`--dry_run` 只打印实际命令。`--lr`、`--signature`、`--hop`、`--way` 可用于预先设定的后续实验。

CPU 上 MovieLens 的逐边训练特征代价较高，本次试跑未完成、未计入结果。原有 seed 1、2 权重均完成重新打分，可用于检查报告。

## 复核与结果再生成

```powershell
python review/audit_materials.py
python review/reevaluate.py
python review/evaluate_run.py --run runs/具体运行目录 --tag retrained_seed0
python review/cluster_bootstrap.py
python review/benchmark_checked.py
python review/build_report.py
python review/render_report.py
```

`reevaluate.py` 对 14 个历史权重重新打分，写到 `review/reevaluation/`，不覆盖 `analysis/` 的历史 JSON。补跑权重另用 `evaluate_run.py`。bootstrap 前需有预测数组，本次已经提供。微基准建议在没有其他训练任务时运行。

单个短名称权重也可用通用入口检查，替换为清单中实际存在的文件：

```powershell
python analysis/tie_aware_eval.py --checkpoint review/checkpoints/ML_1MTOPK_seed1_ml1m.pt --tag manual_check --output_dir review/manual_check
```

短名称权重配有同名 `.pt.json` 配置，不能只复制 `.pt` 丢掉配置。

## 测试

```powershell
python -m unittest discover -s tests -v
```

覆盖训练正例删边、候选打乱、与独立重建小图比较、批量与标量特征一致性、平局期望的枚举验证。实数据比对另存于 `review/training_optimization.json` 和各复算指标文件。

## 历史材料与提交

`log/`、`queue_logs/`、`analysis/` 原有 JSON、`experiment_results.csv` 均为历史记录。旧队列、断点续跑和清理脚本包含原电脑绝对路径；当前复现请使用上述新入口。

交接原报告、上游 README 等备份在 `review/archive/`。保留 ReChorus 的 MIT 许可证，上游说明见 `docs/README_UPSTREAM.md`。

报告已填写第8组、两位成员姓名学号和仓库链接。提交前核对分工安排符合实际，并同步最新版代码。正式压缩包名为 `期末作业-小组编号(8)-杨雯迪-陈诺瑶.zip`，含报告和代码；数据、权重与日志留作独立实验备份。
