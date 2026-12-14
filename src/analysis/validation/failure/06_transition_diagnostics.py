"""Audit the existing CAR-CellGemma panel. Usage: python 06_transition_diagnostics.py [data_v31] [outdir].
Requires Python 3.10+, matplotlib and numpy. No model fitting, raw cell or patient exports.
The globally unseen subset is nested in the perturbation panel. It is never pooled twice.
"""
from pathlib import Path
from collections import defaultdict
import csv, hashlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib import ticker as mticker

HOME=Path(__file__).resolve().parent
SRC=Path(sys.argv[1]) if len(sys.argv)>1 else HOME.parent/'data_v31'
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else HOME
OUT.mkdir(parents=True,exist_ok=True)
FILE=SRC/'external_perturbation_per_example.csv'
assert hashlib.sha256(FILE.read_bytes()).hexdigest()=='cc3f7af94047c90a46337720275e0ffad07b8e4340a673e1cf65f83e5c3fa50a', 'Input differs from the verified benchmark export'
MODELS={'CAR-CellGemma':'V3_1_Dense_PureNeural', 'Without language':'Matched_Dense_ResNet_NoLLM', 'Coexpr-SVD':'Coexpr_SVD_Linear'}
ARMS=list(MODELS)
KEYS={v:k for k,v in MODELS.items()}
METRICS={'Top-512 residual correlation':'deg512_bio_spearman','Transcriptome-wide correlation':'genome_lfc_bio_spearman','Top-20 sign agreement':'top20_bio_dir'}
M=list(METRICS.values())
SEED=20261214
NBOOT=10_000
A='Held-out perturbations'
N='Globally unseen subset'
B='Held-out patients'
C='External cohorts'
P='All transitions'
AXIS={'Axis1_UnseenPerturbations':A,'Axis2_UnseenPatients_Internal':B,'Axis3_UnseenExternal_LOCO':C}
GROUPS=[A,N,B,C]
with FILE.open(encoding='utf-8-sig', newline='') as stream:
    obs={model:{} for model in MODELS}
    for row in csv.DictReader(stream):
        if row['arm'] in KEYS:
            model=KEYS[row['arm']]
            key=(row['axis'],row['cohort_id'],row['example_id'])
            assert key not in obs[model]
            obs[model][key]=row
F=ARMS[0]
master=obs[F]
assert len(master)==288 and len({key[2] for key in master})==288
for model in MODELS:
    assert master.keys()==obs[model].keys()
    for key in master:
        r=obs[model][key]
        for field in ['task_bucket_v3','novel_perturbation_globally']:
            assert r[field]==master[key][field]
        assert all(np.isfinite(float(r[m])) for m in M)
        assert all(-1<=float(r[m])<=1 for m in M[:2]) and 0<=float(r[M[2]])<=1

def score(key,model=F,metric=M[0]):return float(obs[model][key][metric])
def unseen(k):return master[k]['novel_perturbation_globally']=='True'
def panel(group):
    selected=[key for key in master if group==P or AXIS[key[0]]==group or (group==N and AXIS[key[0]]==A and unseen(key))]
    return sorted(selected,key=lambda k:(score(k),k))
def by_cohort(keys):
    d=defaultdict(list)
    for k in keys:d[k[1]].append(k)
    return {key:d[key] for key in sorted(d)}
def rank_cases(keys):
    # For an even count take the lower of the two central observations. Never interpolate an example.
    return [(lab,i+1,keys[i]) for lab,i in [('Lowest',0),('Lower central',(len(keys)-1)//2),('Highest',len(keys)-1)]]
def describe(key):
    # Only public experimental target names and sampling windows are exposed. Patient IDs are not written.
    fields=key[2].split('__')
    if AXIS[key[0]]==A:
        return fields[-4]
    return next((w.replace('_',' ') for w in fields if '_to_' in w),'Clinical transition')
def val(x):
    if isinstance(x,(np.floating,float)):return f'{x:.8f}'
    return x
def write_csv(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='')as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k:val(v) for k,v in row.items()} for row in rows)
ids={key:f'T{i:03d}' for i,key in enumerate(sorted(master),1)}
metric_labels=['Top512_rho','Transcriptome_rho','Top20_fraction']
model_labels=['Full','Without_language','Coexpr_SVD']
def example(k):
    fields=dict(transition=ids[k],test_set=AXIS[k[0]],cohort=k[1],category=master[k]['task_bucket_v3'],
                globally_unseen=unseen(k) if AXIS[k[0]]==A else 'Not applicable')
    for m,ml in zip(ARMS,model_labels):
        fields.update({ml+'_'+q:score(k,m,t) for q,t in zip(metric_labels,M)})
    return fields
assert [(len(panel(g)),len(by_cohort(panel(g))))for g in [P]+GROUPS]==[(288,52),(96,31),(54,24),(96,10),(96,11)]
assert set(panel(N))<set(panel(A))
recs=[]; selected=[]; failures=[]; summary=[]; cohorts=[]; paired=[]; influence=[]; stats={}
for g in [P]+GROUPS:
    keys=panel(g); d=by_cohort(keys)
    for lab,rank,k in rank_cases(keys):
        selected.append(dict(set_for_ranking=g,position=lab,rank=rank,total=len(keys),context=describe(k),**example(k)))
    for i,k in enumerate(keys):
        if g not in (P,N):recs.append(dict(rank_within_test_set=i+1,**example(k)))
        if g==P and score(k)<0:failures.append(dict(global_rank=i+1,context=describe(k),**example(k)))
    for name,metric in METRICS.items():
        for model in ARMS:
            y=np.array([score(k,model,metric)for k in keys])
            summary.append(dict(set=g,metric=name,model=model,n_transitions=len(y),n_cohorts=len(d),
                    minimum=y.min(),q25=np.quantile(y,.25),median=np.median(y),q75=np.quantile(y,.75),
                    maximum=y.max(),mean=y.mean(),negative_count=int((y<0).sum()) if metric!=M[2] else '',
                    zero_count=int((y==0).sum()),negative_cohorts=len({k[1] for k in keys if score(k,model,metric)<0}) if metric!=M[2] else ''))
        cg={m:np.array([np.mean([score(k,m,metric) for k in ks]) for ks in d.values()]) for m in ARMS}
        for i,(c,ks) in enumerate(d.items()):
            vals=[score(k,F,metric)for k in ks]
            cohorts.append(dict(set=g,metric=name,cohort=c,transitions=len(ks),min_full=min(vals),max_full=max(vals),
                negative_full=sum(v<0 for v in vals) if metric!=M[2] else '',
                **{l+'_mean':cg[m][i] for m,l in zip(ARMS,model_labels)}))
        for cmp in ARMS[1:]:
            dif=cg[F]-cg[cmp]
            boot=np.random.default_rng(SEED).choice(dif,(NBOOT,len(dif)),replace=True).mean(axis=1)
            low,hi=np.quantile(boot,[.025,.975])
            omitted=np.array([np.delete(dif,s).mean()for s in range(len(dif))])
            stats[g,metric,cmp]=[dif.mean(),low,hi,int((dif>0).sum()),len(dif)]
            paired.append(dict(set=g,metric=name,comparator=cmp,n_cohorts=len(dif),n_transitions=len(keys),
                    higher=int((dif>0).sum()),equal=int((dif==0).sum()),lower=int((dif<0).sum()),
                    mean_paired_difference=dif.mean(),lower_95=low,upper_95=hi,
                    omit_one_min=omitted.min(),omit_one_max=omitted.max(),omit_one_positive=int((omitted>0).sum()),
                    seed=SEED,resamples=NBOOT))
            for i,c in enumerate(d):
                influence.append(dict(set=g,metric=name,comparator=cmp,omitted_cohort=c,n_omitted=len(d[c]),
                    n_retained=len(keys)-len(d[c]),retained_cohorts=len(dif)-1,omitted_mean_difference=dif[i],retained_mean_difference=omitted[i]))
assert len(recs)==288 and len({r['transition']for r in recs})==288
for name,rows in [('Transitions',recs),('Selected_cases',selected),('Negative_correlations',failures),
    ('Distributions',summary),('Cohort_means',cohorts),('Cohort_comparisons',paired),('Omission_sensitivity',influence)]:
    write_csv(name,rows)
print('Verified',len(recs),'transitions,',len(failures),'negative correlations;',len(selected),'ranked slots.')

# Render at final width. All text, marks and error bars remain vector objects in the PDF.
fonts={x.name for x in font_manager.fontManager.ttflist}
face=next(f for f in ['Arial','Liberation Sans','DejaVu Sans'] if f in fonts)
INK='#19283E'; MUTED='#40516A'; GRID='#DCE4EC'; RUST='#B63428'; TEAL='#007794'; SLATE='#3F5068'; LIGHT='#F2F7F9'
plt.rcParams.update({'font.family':face,'font.size':7.5,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':MUTED,
    'xtick.color':MUTED,'ytick.color':INK,'xtick.labelsize':7,'ytick.labelsize':7.5,'axes.linewidth':.6,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'xtick.major.size':2.6,'xtick.major.width':.5,
    'ytick.major.size':0,'axes.unicode_minus':True,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
W,H=180,174
fig=plt.figure(figsize=(W/25.4,H/25.4),facecolor='white')
def at(x,y,w,h):
    return fig.add_axes((x/W,1-(y+h)/H,w/W,h/H))
def text(x,y,s,fs=7.5,w='normal',c=INK,ha='left',**kwargs):
    return fig.text(x/W,1-y/H,s,ha=ha,va='center',fontsize=fs,color=c,fontweight=w,**kwargs)
def title(y,letter,head):
    text(1.5,y,letter,11,'bold')
    text(9,y,head,8.9,'bold')
def frame(ax,xlim,xticks,show_labels=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(-.5,3.5)
    ax.set_yticks([3,2,1,0]);ax.set_yticklabels(GROUPS if show_labels else ['']*4)
    ax.tick_params(axis='y',pad=5)
    ax.set_xticks(xticks)
    ax.axvspan(xlim[0],xlim[1],ymin=.50,ymax=.75,color=LIGHT,zorder=-5,linewidth=0)
    for y in [.5,1.5,2.5]:ax.axhline(y,color=GRID,lw=.42,zorder=-3)
    for x in xticks:
        if abs(x)>1e-8:ax.axvline(x,color=GRID,lw=.38,ls=(0,(2,2)),zorder=-3)
    ax.axvline(0,color='#8695A8',lw=.73,zorder=-2)
    if show_labels:ax.get_yticklabels()[1].set_color(TEAL)
def legend(y,labels,cols,shapes,filled):
    hs=[Line2D([0],[0],marker=mk,ls='none',ms=4,markerfacecolor=c if f else 'white',mew=.85,mec=c)
        for mk,c,f in zip(shapes,cols,filled)]
    fig.legend(hs,labels,loc='center right',bbox_to_anchor=(.992,1-y/H),frameon=False,fontsize=7.1,
               ncol=len(labels),columnspacing=1,handletextpad=.35,handlelength=.95,borderpad=0)
def swarm(x,ax,d):
    # Deterministic nonoverlapping dot placement, preserving each exact x coordinate.
    width,height=(fig.get_size_inches()*72)*[ax.get_position().width,ax.get_position().height]
    xmm=(x-min(x))*width/np.ptp(ax.get_xlim())
    yy=[]
    for j,v in enumerate(xmm):
        possible=[0.]
        prev=[i for i in range(j) if abs(v-xmm[i])<d]
        for i in prev:
            h=np.sqrt(max(0,d*d-(v-xmm[i])**2))
            possible.extend([yy[i]+h,yy[i]-h])
        yy.append(next(t for t in sorted(possible,key=abs) if all((v-xmm[i])**2+(t-yy[i])**2>=d*d-1e-7 for i in prev)))
    out=(np.array(yy)-(max(yy)+min(yy))/2)*4/height
    if np.max(np.abs(out))>.415:return swarm(x,ax,d*.96)
    return out,d

title(4.7,'a','Residual correlations for individual transitions')
text(146.4,9.2,'Median',7.2,'bold',ha='center')
text(167.1,9.2,'ρ < 0',7.2,'bold',ha='center')
ax=at(36,11.5,99.7,32.4)
frame(ax,(-.32,1.01),[-.2,0,.2,.4,.6,.8,1])
for j,g in enumerate(GROUPS):
    x=np.array([score(k)for k in panel(g)])
    dy,d=swarm(x,ax,2.9)
    for mask,co in [(x>=0,TEAL),(x<0,RUST)]:
        ax.scatter(x[mask],3-j+dy[mask],color=co,s=(d*.90)**2,lw=0,zorder=2)
    y=11.5+(j+.5)*8.1
    text(146.4,y,f'{np.median(x):.3f}',7.6,ha='center')
    text(167.1,y,f'{(x<0).sum()} / {len(x)}',7.6,ha='center')
ax.set_xlabel('Top-512 residual Spearman ρ',fontsize=7.8,labelpad=2)

lefts=[36,85,134];width=43.3
title(58.6,'b','Examples by rank')
legend(58.6,ARMS,[RUST,SLATE,TEAL],['D','o','s'],[1,0,0])
case_names=[['PTPN2 KO','YBX1 KO','CD247 CAR'],['BRD4 KO','TCF7L1','MCT knock-in'],
            ['MM, day 28','MM, late','B-ALL, CD19'],['AML, early','SLE, day 28','GPC3, early']]
assert [[describe(k) for _,_,k in rank_cases(panel(g))] for g in GROUPS]==[
    ['PTPN2','YBX1','CD247'],['BRD4','TCF7L1','MCT'],
    ['pre to d28','pre to late post','infusion to cd19 stim'],
    ['infusion to early post','pre to d28','infusion to early post']]
for i,head in enumerate(['Lowest','Lower middle','Highest']):
    bx=at(lefts[i],68.1,width,33.5)
    frame(bx,(-.405,1.04),[-.4,0,.5,1],show_labels=(i==0))
    bx.set_title(head,fontsize=7.6,pad=4,fontweight='bold')
    for j,g in enumerate(GROUPS):
        k=rank_cases(panel(g))[i][2]
        vals=[score(k,mdl) for mdl in ARMS]
        for model,v,co,mk,off in zip(ARMS,vals,[RUST,SLATE,TEAL],['D','o','s'],[.235,0,-.235]):
            bx.plot(v,3-j+off,marker=mk,color=co,mfc=co if model==F else 'white',ms=3.4,markeredgewidth=.82,zorder=3)
        side=max(vals)<.40
        bx.text(1.0 if side else -.363,3-j,case_names[j][i],fontsize=7.05,ha='right' if side else 'left',va='center',color=MUTED,
                bbox=dict(boxstyle='square,pad=.08',facecolor=LIGHT if j==1 else 'white',edgecolor='none'))
text(106,109.7,'Top-512 residual Spearman ρ',7.8,ha='center')

title(117.1,'c','Mean difference across cohorts')
legend(117.1,['Versus model without language','Versus Coexpr-SVD'],[SLATE,TEAL],['o','s'],[1,1])
for i,head in enumerate(['Top-512 residuals','Transcriptome-wide changes','Top-20 sign agreement']):
    cx=at(lefts[i],127.8,width,34.7)
    xl=[(-.055,.158),(-.055,.158),(-11.,7.)][i]
    ticks=[-.05,0,.05,.10,.15] if i<2 else [-10,-5,0,5]
    frame(cx,xl,ticks,show_labels=i==0)
    cx.set_title(head,fontsize=7.6,pad=4,fontweight='bold')
    for j,g in enumerate(GROUPS):
        for model,col,mk,off in zip(ARMS[1:],[SLATE,TEAL],['o','s'],[.18,-.18]):
            mu,lo,hi,won,n=stats[g,M[i],model]
            unit=100 if i==2 else 1
            assert xl[0]<lo*unit and hi*unit<xl[1]
            cx.errorbar(mu*unit,3-j+off,xerr=[[unit*(mu-lo)],[unit*(hi-mu)]],fmt=mk,elinewidth=1,
                    ecolor=col,mec=col,mfc=col,ms=3.3,mew=.7,capsize=2.0,zorder=3)
    cx.set_xlabel('Difference in Spearman ρ' if i<2 else 'Difference (percentage points)',labelpad=2,fontsize=7.5)
    if i<2:cx.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,pos:'0' if x==0 else f'{x:.2f}'.replace('-','−')))
fig.canvas.draw()
for suffix in ('pdf','png'):
    fig.savefig(OUT/('Transition_diagnostics.'+suffix),dpi=350,metadata={'CreationDate':None,'ModDate':None} if suffix=='pdf' else {})
plt.close(fig)
