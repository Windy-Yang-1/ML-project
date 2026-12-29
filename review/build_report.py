"""Build report and figures strictly from checked result files."""
from pathlib import Path
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
A='Grocery_and_Gourmet_Food'
M='ML_1MTOPK'
FOLDER=ROOT/'review/reevaluation'

def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))

def metric(dataset,tag):
    return json.loads((FOLDER/f'metrics_{dataset}_{tag}.json').read_text(encoding='utf-8'))

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',*['| '+' | '.join(map(str,row))+' |' for row in rows]])

def signed(x):
    return f'{x:+.4f}'

def ci(row):
    return f"{row['delta_instance_weighted']:+.4f} [{row['ci95_user_cluster'][0]:+.4f}, {row['ci95_user_cluster'][1]:+.4f}]"

def main():
    boot=read('review/cluster_bootstrap.json')
    benchmark=read('review/benchmark_checked.json')
    rows=[]
    plans=[(A,'Amazon',[( 'pop','POP'),('bprmf_amazon','BPRMF'),('lightgcn_amazon','LightGCN'),('hop1','BJ 一跳'),('retrained_seed0','BJ 两跳，补跑 seed 0')]),
           (M,'ML-1M',[('pop','POP'),('bprmf_ml1m','BPRMF'),('lightgcn_ml1m','LightGCN'),('hop1_ml1m','BJ 一跳'),('seed1_ml1m','BJ 两跳 seed 1'),('seed2_ml1m','BJ 两跳 seed 2'),('lr3e5_ml1m','BJ 两跳 lr=0.00003')])]
    for dataset,label,models in plans:
        for tag,model in models:
            data=metric(dataset,tag)
            rows.append([label,model,f"{data['HR@5']['expected']:.4f}",f"{data['NDCG@5']['expected']:.4f}"])
    ci_rows=[]
    for dataset,label,tag,ref in [(A,'Amazon','retrained_seed0','hop1'),(A,'Amazon','retrained_seed0','bprmf_amazon'),(A,'Amazon','retrained_seed0','lightgcn_amazon'),
            (M,'ML-1M seed 1','seed1_ml1m','hop1_ml1m'),(M,'ML-1M seed 2','seed2_ml1m','hop1_ml1m'),(M,'ML-1M seed 1','seed1_ml1m','bprmf_ml1m')]:
        ref_label='一跳' if ref.startswith('hop1') else ('BPRMF' if ref.startswith('bprmf') else 'LightGCN')
        comp=boot[dataset][tag]['vs'][ref]
        ci_rows.append([label,ref_label,ci(comp['HR@5_exp']),ci(comp['NDCG@5_exp'])])
    ablation=[]
    for tag,label in [('hop1','一跳、双侧'),('item_only','两跳、仅商品侧'),('user_only','两跳、仅用户侧'),('retrained_seed0','两跳、双侧，补跑'),('sig256','两跳、签名256'),('way3','两跳、三路'),('ext12','延长训练，历史最佳权重')]:
        data=metric(A,tag)
        ablation.append([label,f"{data['HR@5']['expected']:.4f}",f"{data['NDCG@5']['expected']:.4f}"])
    ah=boot[A]['retrained_seed0']['vs']['hop1']['HR@5_exp']
    mh=boot[M]['seed1_ml1m']['vs']['hop1_ml1m']['HR@5_exp']
    low,high=mh['ci95_user_cluster']
    sentence='MovieLens 的多跳优势在用户聚类区间下仍高于零。' if low>0 else 'MovieLens 的多跳优势在用户聚类区间下包含零，尚不能确认其在用户层面显著。'
    acc=next(x for x in benchmark['accuracy'] if x['signature_size']==128 and x['way']==2)
    exact=next(x for x in benchmark['pair_cost'] if x['method']=='exact' and x['way']==3)
    approx=next(x for x in benchmark['pair_cost'] if x['method']=='MinHash' and x['signature_size']==128 and x['way']==3)
    values={
        'main_table':table(['数据集','模型/配置','HR@5','NDCG@5'],rows),
        'ci_table':table(['数据集/主模型','参照','ΔHR@5 [95%区间]','ΔNDCG@5 [95%区间]'],ci_rows),
        'ablation_table':table(['Amazon 配置','HR@5','NDCG@5'],ablation),
        'amazon_hop_delta':signed(ah['delta_instance_weighted']),
        'amazon_hop_relative':f"{ah['delta_instance_weighted']/metric(A,'hop1')['HR@5']['expected']:+.1%}",
        'amazon_bpr_delta':signed(boot[A]['retrained_seed0']['vs']['bprmf_amazon']['HR@5_exp']['delta_instance_weighted']),
        'ml_hop_delta':signed(mh['delta_instance_weighted']),
        'ml_hop_statement':sentence,'mae128':f"{acc['mae']:.5f}",
        'exact3_us':f"{exact['us_per_pair']:.1f}",'minhash3_us':f"{approx['us_per_pair']:.1f}",
    }
    report=(ROOT/'review/report_template.md').read_text(encoding='utf-8')
    for key,value in values.items():
        report=report.replace('{{'+key+'}}',value)
    if re.search(r'\{\{.+?\}\}',report):
        raise ValueError('Unfilled computed report fields')
    (ROOT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    stats={'CJK_characters':len(re.findall(r'[\u4e00-\u9fff]',report)),
           'figures':len(re.findall(r'!\[',report)),
           'counting_note':'CJK character count includes headings/table labels, excludes Latin text and numbers. Final course counting may differ.'}
    if not 3000<=stats['CJK_characters']<=5000:
        raise ValueError(stats)
    (ROOT/'review/report_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    out=ROOT/'figures'
    out.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    chartplans=[(A,'Amazon Grocery',[('pop','POP'),('hop1','BJ 1-hop'),('retrained_seed0','BJ 2-hop new'),('lightgcn_amazon','LightGCN'),('bprmf_amazon','BPRMF')]),
                (M,'MovieLens-1M',[('pop','POP'),('hop1_ml1m','BJ 1-hop'),('seed1_ml1m','BJ 2-hop seed 1'),('seed2_ml1m','BJ 2-hop seed 2'),('lightgcn_ml1m','LightGCN'),('bprmf_ml1m','BPRMF')])]
    for ax,(dataset,title,items) in zip(axes,chartplans):
        vals=[metric(dataset,tag)['HR@5']['expected'] for tag,_ in items]
        colors=['#237d92' if 'seed' in tag else '#97a7b4' for tag,_ in items]
        bars=ax.barh([label for _,label in items],vals,color=colors)
        ax.set_xlim(0,.42)
        ax.set_xlabel('Expected HR@5 (100 sampled candidates)')
        ax.set_title(title,fontweight='bold')
        ax.invert_yaxis()
        ax.spines[['top','right']].set_visible(False)
        ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=9)
    fig.savefig(out/'review_hr5.png',dpi=210)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for way,style in [(2,'o-'),(3,'s--')]:
        data=[x for x in benchmark['accuracy'] if x['way']==way]
        axes[0].plot([x['signature_size'] for x in data],[x['mae'] for x in data],style,label=f'{way}-way')
    axes[0].set(xlabel='Signature length K',ylabel='Mean absolute error',title='Approximation error, item side, hop 1')
    axes[0].set_yscale('log')
    axes[0].legend(frameon=False)
    data=[x for x in benchmark['pair_cost'] if x['method']=='exact' or x['signature_size']==128]
    labels=[('Exact' if x['method']=='exact' else 'MinHash K=128')+f"\n{x['way']}-way" for x in data]
    axes[1].bar(labels,[x['us_per_pair'] for x in data],color=['#97a7b4' if x['method']=='exact' else '#237d92' for x in data])
    axes[1].set(ylabel='Median microseconds per pair',title='One requested output, 7 repeats')
    axes[1].tick_params(axis='x',labelsize=8)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'review_complexity.png',dpi=210)
    plt.close(fig)
    print(stats)
    print(sentence)

if __name__=='__main__':
    main()
