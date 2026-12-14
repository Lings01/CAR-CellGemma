"""Cohort-level sensitivity plots. Run next to the published source CSV or in the paper scripts directory."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

here=Path(__file__).resolve().parent
dst=Path(sys.argv[1]) if len(sys.argv)>1 else (here if (here/'Cohort_differences.csv').is_file() else here.parent/'NBT_review')
dst.mkdir(parents=True,exist_ok=True)
source=here/'Cohort_differences.csv'
full="V3_1_Dense_PureNeural"
refs=["Coexpr_SVD_Linear","Matched_Dense_ResNet_NoLLM"]
names=['Coexpr-SVD','Without language']
tasks=['Held-out perturbations','Held-out patients','External cohorts']
scores=['deg512_bio_spearman','genome_lfc_bio_spearman','top20_bio_dir']
titles=['Residual rank correlation for the top 512 genes','Transcriptome-wide correlation of changes from baseline','Directional agreement for the top 20 genes']
if not source.is_file():
    x=pd.read_csv(here.parent/'data_v31/external_perturbation_per_example.csv')
    x=x[x.arm.isin(refs+[full])]
    raw=[]
    for i,(ax,a) in enumerate(x.groupby('axis')):
        for s in scores:
            m=a.pivot(index=['cohort_id','example_id'],columns='arm',values=s)
            assert m.shape==(96,3) and not m.isna().any().any()
            for j,col in enumerate(refs):
                for c,g in m.groupby(level=0):
                    raw.append((tasks[i],c,len(g),s,names[j],g[full].mean(),g[col].mean(),(g[full]-g[col]).mean()))
    df=pd.DataFrame(raw,columns=['task','cohort','n_transitions','metric','comparator','CAR_CellGemma_mean','comparator_mean','paired_difference'])
    df.to_csv(dst/'Cohort_differences.csv',index=False)
else: df=pd.read_csv(source,float_precision='round_trip')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.linewidth':.55,'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':True,'text.color':'#15293A','axes.edgecolor':'#7B8995','xtick.color':'#32475B','ytick.color':'#32475B'})
fig=plt.figure(figsize=(180/25.4,193/25.4),facecolor='white')
cs=['#126C87','#B65328']
ink='#162E40'
def fmt(value):
    return f'{value:.3f}'.replace('-','−')
def swarm(v,step):
    order=np.argsort(v,kind='stable')
    loc=np.zeros(len(v))
    for k,i in enumerate(order):
        nearby=order[:k][v[i]-v[order[:k]]<step]
        opts=[0]+[a*m*.204 for m in range(1,20) for a in (1,-1)]
        loc[i]=next(q for q in opts if all(((v[i]-v[o])/step)**2+((q-loc[o])/.204)**2>=1 for o in nearby))
    if max(abs(loc))>.49:loc*=.49/max(abs(loc))
    return loc
out=[]
for k,s in enumerate(scores):
    low=[.705,.405,.105][k]
    ax=fig.add_axes([.215,low,.445,.212])
    grid=np.array([7.45,6.25,4.65,3.45,1.85,.65])
    lim=(-.252,.425) if k<2 else (-.249,.25)
    ax.set(xlim=lim,ylim=(-.15,8.25),yticks=[])
    ax.set_xticks(np.arange(-.2,.41 if k<2 else .21,.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: '0' if abs(x)<1e-6 else f'{x:.1f}'.replace('-','−')))
    ax.tick_params(axis='x',length=2.8,width=.55,labelsize=7.2,pad=3)
    for sp in ('left','right','top'):ax.spines[sp].set_visible(False)
    ax.grid(axis='x',color='#E2E7EB',lw=.45)
    ax.axvline(0,lw=.8,color='#3D5669',ls=(0,(3,2)))
    trans=ax.get_yaxis_transform()
    fig.text(.025,low+.253,'abc'[k],weight='bold',fontsize=11,va='baseline')
    fig.text(.063,low+.253,titles[k],weight='bold',fontsize=9,va='baseline')
    def label(x,y,t,**kw):ax.text((x-.215)/.445,y,t,transform=trans,va='center',clip_on=False,**kw)
    for pos,t,al in [(.025,'Test set','left'),(.215,'CAR-CellGemma minus comparator','left'),(.684,'Mean difference (95% CI)','left'),(.977,'Higher','right')]:
        fig.text(pos,low+.224,t,ha=al,fontsize=7.0,fontweight='bold',color='#496071')
    for cut in [5.45,2.65]: ax.plot([-.427,1.72],[cut,cut],lw=.5,color='#D5DFE5',transform=trans,clip_on=False)
    for i,task in enumerate(tasks):
        label(.025,grid[i*2]-.6,['Held-out\nperturbations','Held-out\npatients','External\ncohorts'][i],fontsize=7.5,linespacing=1.16)
        for j,ref in enumerate(names):
            y=grid[2*i+j];clr=cs[j]
            g=df[(df.task==task)&(df.metric==s)&(df.comparator==ref)]
            v=g.paired_difference.to_numpy()
            assert len(v)==[31,10,11][i] and v.min()>lim[0] and v.max()<lim[1]
            lo,hi=np.quantile(np.random.default_rng(20261214).choice(v,(10000,len(v)),replace=True).mean(axis=1),[.025,.975])
            mu=v.mean()
            out.append([task,s,ref,len(v),sum(v>0),mu,lo,hi])
            ax.scatter(v,y+swarm(v,(lim[1]-lim[0])*.014),s=10.3,facecolors='white',edgecolors=clr,linewidth=.65,alpha=.85,zorder=3,marker=['o','^'][j])
            ax.plot([lo,hi],[y,y],lw=1.65,color=clr,zorder=4,solid_capstyle='round')
            ax.scatter(mu,y,s=27,color=clr,edgecolors='white',linewidth=.48,marker='D',zorder=6)
            label(.684,y,f'{fmt(mu)} ({fmt(lo)}, {fmt(hi)})',color=clr,fontsize=7.35)
            label(.974,y,f'{sum(v>0)}/{len(v)}',ha='right',color=clr,weight='bold',fontsize=7.35)
fig.legend(handles=[Line2D([],[],marker='o',color=cs[0],mfc='white',lw=0,label='Versus Coexpr-SVD',ms=4.2),Line2D([],[],marker='^',color=cs[1],mfc='white',lw=0,label='Versus the model without language',ms=4.2),Line2D([],[],color=ink,marker='D',lw=1.4,label='Mean and 95% bootstrap CI',ms=4.2)],loc='lower center',bbox_to_anchor=(.50,.021),ncol=3,frameon=False,handletextpad=.55,columnspacing=1.36,fontsize=7.35)
pd.DataFrame(out,columns=['task','metric','comparator','cohorts','higher','mean_difference','CI_low','CI_high']).to_csv(dst/'Cohort_summary.csv',index=False)
for ending in ['pdf','png']:fig.savefig(dst/('Cohort_sensitivity.'+ending),dpi=350)
