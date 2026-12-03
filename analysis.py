"""CPU-only combined analysis of 45 recorded Tiny ImageNet runs.
Run: python analysis.py --output analysis_output
No training, checkpoint loading, networking or GPU allocation is performed.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER=['R18','A','REG','A_REG','P10','R10','P18','P34','R34','WD','DROP','LS','A_WD','A_DROP','A_LS']
BLUE='#24608C'; ORANGE='#C26930'; GRAY='#687B89'

def sample_stats(values):
    a=np.asarray(values,dtype=float)
    if len(a)<2 or not np.isfinite(a).all():
        raise ValueError('Need at least two finite observations')
    n=len(a); mu=float(a.mean()); sd=float(a.std(ddof=1))
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(n=n,mean=mu,sd=sd,ci_low=mu-half,ci_high=mu+half)

def analyze(evidence, output, verbose=True):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    figures=output/'figures'; figures.mkdir(exist_ok=True)
    tables=output/'tables'; tables.mkdir(exist_ok=True)
    runs=pd.DataFrame(evidence['runs'])
    recorded=pd.DataFrame(evidence['aggregates']).set_index('model')
    calibration=pd.DataFrame(evidence['calibration']).set_index('model')
    histories=pd.DataFrame(evidence['histories'])
    assert len(runs)==45 and not runs.duplicated(['model','seed']).any()
    assert set(runs.model)==set(ORDER)
    assert all(sorted(g.seed.tolist())==[17,29,43] for _,g in runs.groupby('model'))
    rows=[]
    for model in ORDER:
        g=runs[runs.model==model]
        stats=sample_stats(g.top1)
        assert abs(stats['mean']-recorded.loc[model,'Top-1 (%)'])<=.00051
        assert abs(stats['sd']-recorded.loc[model,'SD Top-1'])<=.00051
        assert abs(g.top5.mean()-recorded.loc[model,'Top-5 (%)'])<=.00051
        rows.append(dict(model=model,**stats,top5_mean=g.top5.mean(),
            macro_f1=recorded.loc[model,'Macro-F1 (%)'],gap_pp=recorded.loc[model,'Gap (pp)'],
            dev_top1=recorded.loc[model,'Dev Top-1 (%)'],params=int(recorded.loc[model,'Tham số']),
            train_dev_hours_mean=recorded.loc[model,'Giờ train+dev'],
            ece_mean=calibration.loc[model,'ece_mean_percent'],
            ece_sd=calibration.loc[model,'ece_sd_percent']))
    summary=pd.DataFrame(rows).set_index('model',drop=False)
    p=runs.pivot(index='seed',columns='model',values='top1').sort_index()
    effects=[]; paired=[]
    definitions=[('A − R18',{'A':1,'R18':-1}),('REG − R18',{'REG':1,'R18':-1}),
      ('A_REG − R18',{'A_REG':1,'R18':-1}),('A_REG − A',{'A_REG':1,'A':-1}),
      ('A_WD − A',{'A_WD':1,'A':-1}),('A_DROP − A',{'A_DROP':1,'A':-1}),
      ('A_LS − A',{'A_LS':1,'A':-1}),('A_REG − A_WD',{'A_REG':1,'A_WD':-1}),
      ('WD − R18',{'WD':1,'R18':-1}),('DROP − R18',{'DROP':1,'R18':-1}),
      ('LS − R18',{'LS':1,'R18':-1}),
      ('Tương tác A × REG',{'A_REG':1,'A':-1,'REG':-1,'R18':1}),
      ('A trung bình hai mức REG',{'A':.5,'R18':-.5,'A_REG':.5,'REG':-.5}),
      ('REG trung bình hai mức A',{'REG':.5,'R18':-.5,'A_REG':.5,'A':-.5}),
      ('Tương tác A × WD',{'A_WD':1,'A':-1,'WD':-1,'R18':1}),
      ('Tương tác A × DROP',{'A_DROP':1,'A':-1,'DROP':-1,'R18':1}),
      ('Tương tác A × LS',{'A_LS':1,'A':-1,'LS':-1,'R18':1}),
      ('R10 − P10',{'R10':1,'P10':-1}),('R18 − P18',{'R18':1,'P18':-1}),
      ('R34 − P34',{'R34':1,'P34':-1}),
      ('Lợi thế R34 − lợi thế R10',{'R34':1,'P34':-1,'R10':-1,'P10':1})]
    for contrast,weights in definitions:
        d=sum(p[k]*v for k,v in weights.items())
        effects.append(dict(contrast=contrast,**sample_stats(d)))
        paired.extend(dict(contrast=contrast,seed=int(seed),delta_pp=float(delta)) for seed,delta in d.items())
    effects=pd.DataFrame(effects).set_index('contrast',drop=False)
    paired=pd.DataFrame(paired)
    q1=histories[histories.model.isin(['P10','R10','P18','R18','P34','R34'])].copy()
    milestones=q1[q1.epoch.isin([1,5,10,20,30,40])].groupby(['model','epoch']).agg(
        n=('seed','count'),probe_acc_mean=('probe_acc','mean'),probe_acc_sd=('probe_acc','std'),
        dev_acc_mean=('dev_acc','mean'),dev_ce_mean=('dev_ce','mean')).reset_index()
    # The full-train CE is NOT inferred from probe accuracy, dev CE or plot pixels.
    availability=pd.DataFrame([
        ['heldout_top1_top5_seed',True,'45 complete recorded runs'],
        ['aggregate_f1_gap_ece',True,'15 final displayed tables; rounded aggregates'],
        ['epoch_probe_acc_dev_ce',True,f'{len(histories)}/1800 stdout epoch records'],
        ['last_train_ce_90000_images',False,'Requires result.json from each run'],
        ['per_image_bootstrap',False,'Requires heldout_predictions.npz and matching manifests'],
        ['raw_split_hash_independent_check',False,'Requires protocol.json and split_manifest.json']
    ],columns=['metric','available','evidence'])
    for name,frame in [('summary',summary),('paired_effects',effects),('paired_by_seed',paired),
        ('q1_observed_milestones',milestones),('data_availability',availability),('runs',runs)]:
        frame.to_csv(tables/f'{name}.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
    paths=[]
    def save(fig,name):
        fig.savefig(figures/f'{name}.png',dpi=220,bbox_inches='tight')
        fig.savefig(figures/f'{name}.pdf',bbox_inches='tight')
        paths.append(str(figures/f'{name}.png')); plt.close(fig)
    s=summary.sort_values('mean')
    fig,ax=plt.subplots(figsize=(8.5,6.1)); y=np.arange(len(s))
    ax.errorbar(s['mean'],y,xerr=s.sd,fmt='none',ecolor=GRAY,capsize=3)
    ax.scatter(s['mean'],y,c=[ORANGE if m=='A_REG' else BLUE for m in s.model],s=45,zorder=3)
    for i,(m,r) in enumerate(s.iterrows()): ax.text(r['mean']+.9,i,f'{r["mean"]:.2f} ± {r.sd:.2f}',va='center',fontsize=9)
    ax.set(yticks=y,yticklabels=s.model,xlabel='Heldout Top-1 (%)',xlim=(35,65),title='Kết quả 15 cấu hình trên cùng split')
    ax.grid(axis='x',alpha=.18); fig.text(.13,.01,'Điểm: trung bình 3 seed; thanh sai số: SD giữa seed. Checkpoint chọn theo dev.',fontsize=9)
    save(fig,'01_top1_overview')
    names=[x[0] for x in definitions[:11]]
    sub=effects.loc[names].iloc[::-1]; fig,ax=plt.subplots(figsize=(8.5,5.8))
    yy=np.arange(len(sub)); err=np.vstack([sub['mean']-sub.ci_low,sub.ci_high-sub['mean']])
    ax.errorbar(sub['mean'],yy,xerr=err,fmt='o',color=BLUE,ecolor=GRAY,capsize=3)
    ax.axvline(0,color=ORANGE,lw=1); ax.set(yticks=yy,yticklabels=sub.contrast,xlabel='Chênh lệch Top-1 (điểm phần trăm)',title='Hiệu số ghép cặp theo seed')
    ax.grid(axis='x',alpha=.15); fig.text(.13,.01,'CI 95% Student t, n = 3 cặp, df = 2; mang tính thăm dò, chưa hiệu chỉnh đa so sánh.',fontsize=8.5)
    save(fig,'02_paired_q2')
    fig,ax=plt.subplots(figsize=(7.8,3.8))
    for label,models,color in [('Không REG',['R18','A'],BLUE),('Có REG',['REG','A_REG'],ORANGE)]:
        vals=summary.loc[models]; ax.errorbar([0,1],vals['mean'],yerr=vals.sd,marker='o',lw=2,capsize=4,label=label,color=color)
        for x,(_,r) in enumerate(vals.iterrows()):
            offset=(12,-24 if label=='Không REG' else 13) if x==0 else (8,5)
            ax.annotate(f'{r["mean"]:.2f}',(x,r['mean']),xytext=offset,textcoords='offset points')
    ax.set(xticks=[0,1],xticklabels=['Không augmentation','Có augmentation'],ylabel='Heldout Top-1 (%)',title='Thiết kế nhân tố 2 × 2',xlim=(-.15,1.3),ylim=(40.5,61))
    ax.legend(loc='upper left'); ax.grid(axis='y',alpha=.2); fig.tight_layout(); save(fig,'03_factorial')
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
    for ax,depth in zip(axes,[10,18,34]):
        for prefix,color in [('P',GRAY),('R',BLUE)]:
            g=q1[q1.model==f'{prefix}{depth}'].groupby('epoch').probe_acc.agg(['mean','std','count']).reindex(range(1,41))
            # Missing saved stdout is shown as a gap, not imputed.
            g.loc[g['count']!=3,['mean','std']]=np.nan
            ax.plot(g.index,g['mean'],color=color,label=f'{prefix}{depth}')
            ax.fill_between(g.index,(g['mean']-g['std']).to_numpy(),(g['mean']+g['std']).to_numpy(),color=color,alpha=.12)
        ax.set(title=f'Độ sâu {depth}',xlabel='Epoch',ylim=(0,103));ax.grid(alpha=.15);ax.legend(loc='lower right')
    axes[0].set_ylabel('Train probe sạch Top-1 (%)'); fig.suptitle('Hội tụ trên 2000 ảnh train probe cố định',fontsize=12,fontweight='bold')
    fig.tight_layout(rect=(0,.04,1,.93));fig.text(.08,.01,'Trung bình ± SD; chỉ nối điểm có đủ 3 seed. Probe accuracy không thay thế CE toàn bộ train.',fontsize=9)
    save(fig,'04_q1_probe_accuracy')
    chosen=['R18','A','WD','A_WD','A_DROP','A_LS','A_REG']
    ss=summary.loc[chosen]; fig,axes=plt.subplots(1,2,figsize=(9.5,4))
    axes[0].bar(chosen,ss.gap_pp,color=BLUE); axes[0].set(title='Khoảng cách train và heldout',ylabel='Gap (điểm phần trăm)')
    axes[1].bar(chosen,ss.ece_mean,yerr=ss.ece_sd,capsize=3,color=ORANGE); axes[1].set(title='Calibration của confidence',ylabel='Top-label ECE (%)')
    for ax in axes:ax.tick_params(axis='x',rotation=40);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,'05_gap_calibration')
    fig,ax=plt.subplots(figsize=(7.8,3.7))
    for pref,col in [('P',GRAY),('R',BLUE)]:
        ss=summary.loc[[f'{pref}{d}' for d in [10,18,34]]]
        ax.errorbar([10,18,34],ss['mean'],yerr=ss.sd,marker='o',capsize=4,color=col,label='Plain' if pref=='P' else 'Residual')
    ax.set(xticks=[10,18,34],xlabel='Độ sâu danh nghĩa',ylabel='Heldout Top-1 (%)',title='Tương tác giữa độ sâu và kiến trúc')
    ax.legend();ax.grid(alpha=.18);fig.tight_layout();save(fig,'06_depth_generalization')
    if verbose:
        print('Kiểm tra dữ liệu: 15 cấu hình × 3 seed = 45 lượt; mean/SD khớp bảng gốc.')
        print('Số liệu Q1 từ log được tổng hợp trên tập train probe 2.000 ảnh.')
        print(summary[['model','mean','sd','top5_mean','macro_f1','gap_pp','ece_mean']].to_string(index=False,float_format=lambda v:f'{v:.3f}'))
        print(effects[['contrast','mean','sd','ci_low','ci_high']].to_string(index=False,float_format=lambda v:f'{v:.3f}'))
    return dict(summary=summary,effects=effects,paired=paired,milestones=milestones,availability=availability,figures=paths)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='analysis_output');args=parser.parse_args()
    evidence=json.loads((Path(__file__).resolve().parent/'data/evidence.json').read_text())
    analyze(evidence,args.output)
