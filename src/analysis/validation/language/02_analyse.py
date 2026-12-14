"""Paired fixed-checkpoint comparisons. No model or patient data are required for this step."""
from pathlib import Path
import os
OUT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(OUT/'.cache/matplotlib')
import numpy as np, pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib import font_manager
import json
A=pd.read_csv(OUT/'prompt_audit.csv').set_index('example_id',verify_integrity=True)
T=pd.read_csv(OUT/'transition_scores.csv')
assert len(T)==576 and len(A)==96 and A.editable.sum()==54
assert len(T.loc[T.status=='rerun'])==312
assert T.groupby('variant').example_id.nunique().eq(96).all()
assert T.groupby('example_id').variant.nunique().eq(6).all()
assert np.isfinite(T.select_dtypes('number').values).all()
assert all(A.loc[A.editable,f'shuffle{k}_edges_changed'].eq(A.loc[A.editable,'n_edges']).all() for k in range(1,4))
M=['deg512_bio_spearman','genome_lfc_bio_spearman','top20_bio_dir','top50_bio_spearman','delta_rmse']
plots=['identity','shuffled','no_language']
C=['identity','shuffled','no_language','shuffle1','shuffle2','shuffle3']
SETS={'all':A.index,'with_edges':A.index[A.editable],'no_edges':A.index[~A.editable],'globally_unseen':A.index[A.globally_unseen],'globally_unseen_with_edges':A.index[A.editable&A.globally_unseen]}
def test(v):
    # Two-sided conditional signed-rank test with midranks; omit zero differences.
    # Doubling midranks gives an integer lattice. Dynamic programming counts all
    # equally likely assignments of signs, including tied absolute values.
    v=v[v!=0]
    if not len(v): return 1.
    ranks=np.rint(2*rankdata(abs(v),method='average')).astype(int)
    limit=int(min(sum(ranks[v>0]),sum(ranks[v<0])))
    freq=[1]+[0]*limit
    for w in map(int,ranks):
        for val in range(limit,w-1,-1):
            freq[val]+=freq[val-w]
    return min(1.,2*sum(freq)/(1<<len(v)))
def boot(n):
    return np.random.default_rng(20261214).integers(0,n,size=(10000,n))
stats=[];coh=[];paired=[]
for m in M:
    wide=T.pivot(index='example_id',columns='variant',values=m).loc[A.index]
    assert (wide.loc[~A.editable,['identity','shuffle1','shuffle2','shuffle3']].sub(wide.loc[~A.editable,'full'],axis=0)==0).all().all()
    wide['shuffled']=wide[['shuffle1','shuffle2','shuffle3']].mean(axis=1)
    wide.loc[~A.editable,'shuffled']=wide.loc[~A.editable,'full']
    z=wide.join(A[['cohort_id','perturbation','editable','globally_unseen']])
    paired.append(z.assign(metric=m))
    for subset,ix in SETS.items():
        d=z.loc[ix]
        g=d.groupby('cohort_id',sort=True)[['full']+C].mean()
        coh.append(g.assign(subset=subset,metric=m,n_transitions=d.groupby('cohort_id').size()))
        for agg,frame in [('transition',d),('cohort',g)]:
            b=boot(len(frame))
            for c in C:
                v=np.round((frame.full-frame[c]).to_numpy(),12)
                ci=np.quantile(v[b].mean(axis=1),[.025,.975])
                stats.append(dict(subset=subset,metric=m,weight=agg,comparator=c,n_transitions=len(ix),n_cohorts=len(g),n_perturbations=d.perturbation.nunique(),full=frame.full.mean(),control=frame[c].mean(),difference=v.mean(),lower=ci[0],upper=ci[1],positive=(v>0).sum(),ties=(v==0).sum(),negative=(v<0).sum(),p_nominal=test(np.round(v,12))))
df=pd.DataFrame(stats)
df.to_csv(OUT/'paired_summary.csv',index=False,float_format='%.10g')
pd.concat(coh).to_csv(OUT/'cohort_scores.csv',float_format='%.10g')
pd.concat(paired).to_csv(OUT/'paired_scores.csv',float_format='%.10g')
print(df[(df.subset.isin(['all','with_edges']))&(df.metric.isin(M[:2]))&(df.comparator.isin(plots))].round(5).to_string(index=False))
print('Token counts, altered prompts:',A[A.editable][['n_edges','full_tokens','identity_tokens']].describe().round(2))
print('Perturbation identities',A[A.editable].perturbation.nunique())
# Multi-panel visual at 180 mm width. One point per transition in b, two weighting schemes in c–d.
ink='#192A3D';grey='#636F7C';light='#DDE3E8';blue='#245A90';orange='#B44912';teal='#00776B'
font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':font,'font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.edgecolor':ink,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(180/25.4,149/25.4),facecolor='white')
def label(x,y,l,t):
    fig.text(x,y,l,weight='bold',fontsize=12,va='bottom')
    fig.text(x+.037,y+.001,t,weight='bold',fontsize=9,va='bottom')
label(.015,.954,'a','Functional relations in the prompt')
label(.52,.954,'b','Effect of removing relations')
label(.015,.485,'c','Top-512 residuals')
label(.52,.485,'d','Transcriptome-wide changes')
ax=fig.add_axes([.155,.626,.315,.275]);ax.tick_params(axis='y',length=0)
categories=['crispr_ko','crispr_i','crispr_a','crispr_ki','orf_oe','car_construct','drug','chronic_stim']
lab=['Knockout','Interference','Activation','Knock-in','Overexpression','CAR construct','Drug','Stimulation']
count=A.groupby(['modality','editable']).size().unstack(fill_value=0).reindex(categories)
y=np.arange(8);ax.barh(y,count[True],color=teal,height=.66);ax.barh(y,count[False],left=count[True],color='#C2CCD5',height=.66)
ax.set_yticks(y,lab);ax.invert_yaxis();ax.set_xlabel('Transitions',labelpad=3);ax.set_xlim(0,39);ax.set_xticks([0,10,20,30])
for i,total in enumerate(count.sum(axis=1)):ax.text(total+.7,i,str(total),va='center',fontsize=7.5)
ax.legend(['Present (54)','Absent (42)'],loc='lower right',bbox_to_anchor=(1.05,.27),borderpad=.1,labelspacing=.5,frameon=False,handlelength=1.1,fontsize=7.4)
ax=fig.add_axes([.621,.626,.345,.275])
x=T[T.variant=='identity'].set_index('example_id').loc[SETS['with_edges'],M[0]].to_numpy()
y=T[T.variant=='full'].set_index('example_id').loc[SETS['with_edges'],M[0]].to_numpy()
bounds=[min(x.min(),y.min())-.035,max(x.max(),y.max())+.035]
ax.plot(bounds,bounds,color=grey,lw=.8,ls='--',zorder=1);ax.scatter(x,y,s=16,color=teal,alpha=.82,edgecolor='white',linewidth=.35,zorder=2)
ax.set_xlim(*bounds);ax.set_ylim(*bounds);ax.set_xlabel('Identity only, Spearman ρ',labelpad=3);ax.set_ylabel('Full prompt, Spearman ρ',labelpad=4)
ax.text(.03,.97,'Top-512, n = 54',transform=ax.transAxes,va='top',fontsize=7.6)
for axis in [ax.xaxis,ax.yaxis]:axis.set_major_locator(MaxNLocator(nbins=5))
fig.legend(handles=[Line2D([0],[0],color=blue,marker='o',label='Equal weight per transition',lw=1.15,ms=4),Line2D([0],[0],color=orange,marker='D',label='Equal weight per cohort',lw=1.15,ms=4)],ncol=2,loc='upper center',bbox_to_anchor=(.52,.483),frameon=False,fontsize=7.8)
for j,m in enumerate(M[:2]):
    ax=fig.add_axes([.166+.504*j,.099,.31,.318])
    region=df[(df.metric==m)&(df.subset.isin(['with_edges','all']))&df.comparator.isin(plots)]
    ax.axvline(0,color=grey,lw=.8,ls='--');ax.axhline(3.04,lw=.6,c=light)
    ticks=[5.7,4.7,3.7,2.1,1.1,.1]
    for offset,(agg,color,marker) in enumerate([('transition',blue,'o'),('cohort',orange,'D')]):
        block=region[region.weight==agg].set_index(['subset','comparator'])
        for y,(subset,c) in zip(ticks,[(s,c) for s in ['with_edges','all'] for c in plots]):
            r=block.loc[subset,c]
            ax.errorbar(r.difference,y+.14-offset*.28,xerr=[[r.difference-r.lower],[r.upper-r.difference]],color=color,fmt=marker,markersize=4,capsize=2.2,elinewidth=1.05,capthick=.8,markeredgecolor='white',markeredgewidth=.35)
    ax.set_yticks(ticks,['Identity only','Shuffled genes','No text encoder']*2)
    ax.tick_params(axis='y',length=0,pad=4);ax.spines['left'].set_visible(False)
    ax.set_ylim(-.48,6.51);ax.set_xlabel('Difference in Spearman ρ',labelpad=3)
    ax.set_xlim(*([-.092,.092] if j==0 else [-.025,.031]));ax.set_xticks([-.08,-.04,0,.04,.08] if j==0 else [-.02,-.01,0,.01,.02,.03]);ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    for fy,t in [(6.31,'With relations (54 transitions, 15 cohorts)'),(2.68,'Full panel (96 transitions, 31 cohorts)')]:
        ax.text(-.43,fy,t,transform=ax.get_yaxis_transform(),size=7.5,weight='bold',ha='left',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=.1))
fig.text(.515,.014,'Full prompt minus comparator · bars show 95% bootstrap intervals',ha='center',va='bottom',fontsize=7.6,color=grey)
for ext in ['pdf','png']:fig.savefig(OUT/('Language_ablation.'+ext),dpi=350)
