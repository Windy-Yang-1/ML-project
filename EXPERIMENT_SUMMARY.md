# 实验结果来源

主实验结果见 `review/reevaluation/metrics_*.json`，统计分析见 `review/cluster_bootstrap.json`，近似误差与计算成本见 `review/benchmark_checked.json`。根目录 `experiment_results.csv` 为历史运行记录，正式报告采用上述重新评估的指标。

最终报告新增证据见 `review/deadline/summary.json`：仅包含三次完整六轮的 Amazon 参数对齐训练、已完成的全库排序、原始 Gowalla 一阶基线核验。未完成训练不计入报告。最终正文由 `review/build_final_fast.py` 生成。
