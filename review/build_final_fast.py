"""Improve the submission using completed evidence only; never starts training."""
from pathlib import Path
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'review'))
import build_report

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rows]])

def main():
    build_report.main()
    summary=json.loads((ROOT/'review/deadline/summary.json').read_text(encoding='utf-8'))
    report=(ROOT/'FINAL_REPORT.md').read_text(encoding='utf-8')
    rows=[]
    labels={'deadline_amazon_naive_s0':'一跳两路，仿射哈希','deadline_amazon_extended_s0':'两跳三路，仿射哈希',
            'deadline_amazon_permutation_extended_s0':'两跳三路，随机排列'}
    for job in summary['completed_training_runs']:
        if job['run_id'] not in labels:
            continue
        metrics=job['sampled_test_log_metrics']
        rows.append([labels[job['run_id']],job['epochs_completed'],f"{metrics['HR@5']:.4f}",f"{metrics['NDCG@5']:.4f}",f"{metrics['NDCG@20']:.4f}"])
    training=table(['Amazon 配置','轮数','HR@5','NDCG@5','NDCG@20'],rows)
    full_rows=[]
    full_labels={'bprmf_amazon':'BPRMF','lightgcn_amazon':'LightGCN','exact_jaccard':'精确一阶 Jaccard',
        **labels,'bprmf_ml1m':'BPRMF','lightgcn_ml1m':'LightGCN','retained_seed1_final_check':'原主配置 seed 1'}
    for dataset,label,tags in [('Grocery_and_Gourmet_Food','Amazon 512用户',['exact_jaccard','bprmf_amazon','lightgcn_amazon',*labels]),
          ('ML_1MTOPK','ML-1M 全部226用户',['exact_jaccard','bprmf_ml1m','lightgcn_ml1m','retained_seed1_final_check'])]:
        for tag in tags:
            key='full_'+dataset+'_'+tag
            if key not in summary['full_catalog_evaluations']:
                continue
            data=summary['full_catalog_evaluations'][key]
            full_rows.append([label,full_labels[tag],f"{data['summary']['Recall@20']:.4f}",f"{data['summary']['NDCG@20']:.4f}"])
    full=table(['范围','模型/配置','Recall@20','NDCG@20'],full_rows)
    original=summary['original_gowalla_exact_baseline']
    ours=original['summary']
    paper=original['paper_table3_one_hop']
    original_table=table(['Gowalla 一阶 Jaccard','Recall@20','NDCG@20','Recall@40','NDCG@40'],
        [[label,*[f'{values[key]:.4f}' for key in ['Recall@20','NDCG@20','Recall@40','NDCG@40']]] for label,values in [('论文表3',paper),('同源数据实测',ours)]])
    section=f'''### 4.4 补充参数对齐与全库排序复验

为检验差异是否与配置有关，补充 Amazon 单种子实验：嵌入八维、学习率0.01、批大小六十四、固定上限六轮，按验证 NDCG@20 选权重；扩展模型为两跳三路、签名256。这些数值取自论文正文，但数据、MLP细节和训练边处理仍沿用本项目。共完成以下三组配置。本表取训练日志中的 ReChorus 悲观口径，不能与前文期望口径混算。

{training}

同预算仿射哈希模型中，扩展后的抽样 HR@5 高于一跳。显式随机排列进一步对齐 MinHash 的排列构造；在本表相同口径下，其 NDCG@5 为0.2207，略高于仿射扩展模型的0.2196，HR@5 为0.3231，略低于0.3240。两种签名构造的单种子差异较小，尚不足以判断哪一种稳定更优；一跳与扩展模型同时改变了跳数和路数，也不能将二者差异单独归因于跳数。

另作全库排序：每位用户对全部商品评分，排除训练、验证正例，把所有测试正例作为相关商品，计算用户等权 Recall/NDCG，并对精确平局取随机排序期望。Amazon 用户在打分前固定随机抽取512位，不能代表完整测试覆盖；MovieLens使用全部226位测试用户。

{full}

在 Amazon 子样本上，仿射扩展模型的全库 Recall@20 为0.0547，低于同预算一跳的0.0645；配对用户 bootstrap 差值区间包含零。随机排列扩展为0.0703，仍未超过 BPRMF 的0.0840。说明抽样候选下的增益不能直接外推到全库排序；本次未稳定恢复论文对强基线的优势。

### 4.5 论文同源 Gowalla 数据的基线核验

进一步取得论文引用的 BIGCF 公开 Gowalla 划分[5]。用户数50821、商品数57440、训练交互1172425均与论文表2一致，训练和测试没有交互重叠。无需训练的精确一阶 Jaccard 已在全部{original['n_test_users']}位有测试正例的用户上完成全库排序；未用测试结果调整参数。

{original_table}

Recall@20与论文绝对相差约0.0063，NDCG@20相差约0.0037。统计匹配和数值接近支持该基线实现的合理性，但不足以证明作者评测代码完全一致，更不能解释为超越原论文。Gowalla 扩展模型及其他未完成训练不列入结果；完整原始数据、多个种子和作者验证划分仍未全部对齐。

'''
    report=report.replace('## 5 可复现性与局限',section+'## 5 可复现性与局限')
    report=report.replace('数据集、部分参数和评测协议与论文原实验不同，属于课程场景下的适配复现，不声称已复现原论文的完整数值结果或全部性能结论。',
        '主体实验采用课程数据及抽样候选，另补充全库排序与同源 Gowalla 一阶基线复验；部分参数和协议仍未完全对齐，不声称已复现原论文全部性能结论。')
    report=report.replace('可观察到多跳和双侧信息在当前设置下的贡献，但相似度路线没有普遍超过 BPRMF、LightGCN。',
        '抽样候选设置下可观察到多跳和双侧信息的贡献，全库排序复验未显示稳定优势；相似度路线没有普遍超过 BPRMF、LightGCN。')
    report+='\n\n[5] Yi Zhang, Lei Sang, Yiwen Zhang. BIGCF (SIGIR 2024) 公开数据与实现：https://github.com/BlueGhostYi/BIGCF。本文使用其公开 Gowalla 划分核验一阶基线。\n'
    count=len(re.findall('[\u4e00-\u9fff]',report))
    if not 3000<=count<=5000:
        raise ValueError('Report Chinese character count outside course range: '+str(count))
    (ROOT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    (ROOT/'review/report_stats.json').write_text(json.dumps({'CJK_characters':count,'figures':2,'completed_extra_training_runs':len(rows)},indent=2),encoding='utf-8')
    print('Final CJK count',count,'extra completed runs',len(rows))

if __name__=='__main__':
    main()
