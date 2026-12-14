"""Study-held-out, residualised calibration challenge. Run in calibration/ next to paired/.
CPU only. No model or patient rows are written. Outputs are aggregate summaries.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import sys,json,hashlib,itertools,tempfile
import numpy as np
import pandas as pd
import sklearn,scipy
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.optimize import minimize,minimize_scalar
ROOT=Path(__file__).resolve().parent
PAIRED=ROOT.parent/'paired'
sys.dont_write_bytecode=True
sys.path.insert(0,str(PAIRED))
import paired_data as data
hashfile=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
src={x.name:hashfile(x) for x in (PAIRED/'paired_data.py',PAIRED/'time_matched.npz',ROOT/'design.md',Path(__file__))}
assert src['paired_data.py']=='59e91f9b166521b72c8be1b11e9d852d3ffa7f01a5df89a8c7b5b2afe2c39cb8'
assert src['time_matched.npz']=='af4f833ff2f4cbeb259db962b572ed84ec8ec192168a7e9b881e6f08375e88c0'
assert src['design.md']=='407ea35ba5ff44af3ee4884ed561e19f8df102d73ac83b7ffcf04c9df0905d7d'
class AuditRoot:
    def __init__(self,work):self.work=work
    def __truediv__(self,x):
        return (PAIRED if x=='time_matched.npz' else self.work)/x
with tempfile.TemporaryDirectory(dir=ROOT) as td:
    data.ROOT=AuditRoot(Path(td))
    q=data.read_data()
assert q.time_match.all() and len(q)==232
mods=data.five
SEED=20261214
B=10000
PEN=.005
ALPHA=1.
METHODS=['training_median','carry_forward','own_ridge','ridge']
TEST='calibrated'
BASE='measured_stack'
def extract(g,prefix):return g[data.cols(prefix,mods)].to_numpy(float)
def assert_split(df,tr,te):
    assert tr.sum() and te.sum() and not np.any(tr & te)
    for col in ['patient_id','cohort_id','loco_group']:
        assert not set(df.loc[tr,col])&set(df.loc[te,col]),col
def components(df,tr,te,x,y,d):
    assert_split(df,tr,te)
    # Only levels seen in the training fold contribute an indicator.
    fields=['baseline_timepoint','baseline_compartment_type']
    tf=pd.get_dummies(df.loc[tr,fields].astype(str),dtype=float)
    vf=pd.get_dummies(df.loc[te,fields].astype(str),dtype=float).reindex(columns=tf.columns,fill_value=0)
    b=np.c_[x[tr],tf.values]; a=np.c_[x[te],vf.values]
    def fit(z,zz,target):
        sc=StandardScaler().fit(z)
        reg=Ridge(alpha=ALPHA,solver='svd').fit(sc.transform(z),target)
        return reg.predict(sc.transform(zz))
    ridge=fit(b,a,y[tr])
    via_base=fit(b,a,d[tr])
    own=np.column_stack([fit(x[tr,j:j+1],x[te,j:j+1],y[tr,j]) for j in range(x.shape[1])])
    median=np.tile(np.median(y[tr],axis=0),(te.sum(),1))
    components=np.stack([median,x[te],own,ridge],axis=-1)
    direct=fit(np.c_[b,d[tr]],np.c_[a,d[te]],y[tr])
    return components,d[te]-via_base,direct

def optimisation(df,tr,x,y,d):
    inner=np.zeros((len(df),5,4)); inn_z=np.zeros_like(x);seen=np.zeros(len(x),int)
    for group in sorted(df.loc[tr,'loco_group'].unique()):
        valid=tr & df.loco_group.eq(group).to_numpy()
        train=tr & ~valid
        inner[valid],inn_z[valid],_=components(df,train,valid,x,y,d)
        seen[valid]+=1
    assert np.array_equal(seen,tr.astype(int))
    a=inner[tr].reshape(-1,4);r=inn_z[tr].ravel();t=y[tr].ravel()
    def obj(w):
        return np.abs(a@w-t).mean()+PEN*np.square(w-.25).sum()
    def der(w):
        return (np.sign(a@w-t)@a)/len(t)+2*PEN*(w-.25)
    opt=minimize(obj,np.full(4,.25),jac=der,method='SLSQP',bounds=[(0.,1.)]*4,
        constraints={'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones(4)},options={'ftol':1e-12,'maxiter':1200})
    assert opt.success and abs(opt.x.sum()-1)<1e-7
    w=opt.x
    z0=a@w-t
    loss=lambda h:np.abs(z0+h*r).mean()+PEN*h*h
    fit=minimize_scalar(loss,bounds=(0,1),method='bounded',options={'xatol':1e-12})
    assert fit.success
    shrink=min([0.,float(fit.x),1.],key=loss)
    return w,shrink,float(np.abs(z0).mean()),float(np.abs(z0+shrink*r).mean())
def summarize(y0,y1,groups):
    # y0 is reference MAE; y1 is the proposed model MAE.
    gap=y0-y1
    gu=sorted(set(groups))
    gi=[np.where(groups==u)[0] for u in gu]
    sums=np.array([gap[i].sum() for i in gi]);n=np.array([len(i) for i in gi])
    re=np.random.default_rng(SEED).integers(len(gi),size=(B,len(gi)))
    boot=sums[re].sum(1)/n[re].sum(1)
    lo,hi=np.quantile(boot,[.025,.975])
    flips=np.array(list(itertools.product([-1.,1.],repeat=len(gi))))@sums
    p=(abs(flips)>=abs(sums.sum())-1e-12).mean()
    omit=(gap.sum()-sums)/(len(gap)-n)
    return dict(n=len(gap),groups=len(gu),calibrated_mae=y1.mean(),comparator_mae=y0.mean(),gain=gap.mean(),
                ci_low=lo,ci_high=hi,gain_pct=100*gap.mean()/y0.mean(),better_patients=int((gap>1e-12).sum()),
                ties=int((abs(gap)<=1e-12).sum()),better_groups=int((sums>1e-12).sum()),equal_group_gain=(sums/n).mean(),
                omit_group_min=omit.min(),omit_group_max=omit.max(),sign_flip_p=p)
def holm(x):
    i=np.argsort(x)
    return np.minimum(1,np.maximum.accumulate(np.asarray(x)[i]*np.arange(len(x),0,-1))[np.argsort(i)])
overall=[]; prog=[]; folds=[]; group_summary=[]; predictions=[]; diagnostic=[]
for win in ['early_post','d28']:
    g=q[q.window==win].copy().reset_index(drop=True)
    assert g.patient_id.is_unique and g.loco_group.notna().all()
    x=extract(g,'base_hm_t_'); y=extract(g,'post_hm_t_'); d=extract(g,'vdelta_t_hm_')
    dom=extract(g,'domain_')
    assert np.isfinite([x,y,d,dom]).all()
    ext=g.external.to_numpy(bool)
    assert ext.sum()==(71 if win=='early_post' else 37)
    internal=(~ext) & (~g.loco_group.isin(g.loc[ext,'loco_group'])).to_numpy()
    eligible=ext & g.block.map(g[ext].block.value_counts()).ge(2).to_numpy()
    for setting in ['leave_study_out','internal_only']:
        pred={k:np.full_like(y,np.nan) for k in METHODS+['training_mean','raw_simulation','domain_shift','naive_ridge_augmented',BASE,'unshrunk',TEST]}
        seen=np.zeros(len(g),int)
        outer=sorted(g.loc[ext,'loco_group'].unique()) if setting=='leave_study_out' else ['all_external']
        for group in outer:
            if setting=='leave_study_out':
                te=ext & g.loco_group.eq(group).to_numpy(); tr=g.loco_group.ne(group).to_numpy()
            else:
                te=ext;tr=internal
            assert_split(g,tr,te)
            seen[te]+=1
            w,weight,base_cv,full_cv=optimisation(g,tr,x,y,d)
            a,z,naive=components(g,tr,te,x,y,d)
            for j,m in enumerate(METHODS):pred[m][te]=a[:,:,j]
            pred['training_mean'][te]=y[tr].mean(0)
            pred['raw_simulation'][te]=x[te]+d[te]
            pred['domain_shift'][te]=x[te]+dom[te]
            pred['naive_ridge_augmented'][te]=naive
            pred[BASE][te]=a@w
            pred['unshrunk'][te]=a@w+z
            pred[TEST][te]=a@w+weight*z
            folds.append(dict(window=win,training=setting,held_out_group=group,n_training=tr.sum(),
                 n_training_groups=g.loc[tr,'loco_group'].nunique(),n_test=te.sum(),**{f'w_{m}':v for m,v in zip(METHODS,w)},
                 correction_weight=weight,inner_stack_mae=base_cv,inner_corrected_mae=full_cv))
        assert np.array_equal(seen,ext.astype(int))
        for m in pred:
            assert np.isfinite(pred[m][ext]).all()
            pred[m]=np.maximum(0,pred[m])
        for sub,mask in [('all_external',ext),('exchangeable',eligible)]:
            keys=dict(window=win,training=setting,population=sub)
            gr=g.loco_group.to_numpy()[mask]
            err={m:np.abs(v[mask]-y[mask])for m,v in pred.items()}
            for m in pred:
                if m==TEST:continue
                overall.append(dict(**keys,comparator=m,**summarize(err[m].mean(1),err[TEST].mean(1),gr)))
                if m in [BASE,'ridge','raw_simulation','carry_forward']:
                    for j,p in enumerate(mods):
                        prog.append(dict(**keys,programme=p,comparator=m,**summarize(err[m][:,j],err[TEST][:,j],gr)))
            for model,a in pred.items():
                for j,p in enumerate(mods):
                    r=a[mask,j]-y[mask,j]
                    diagnostic.append(dict(**keys,model=model,programme=p,n=mask.sum(),mae=np.abs(r).mean(),
                        rmse=np.mean(r*r)**.5,bias=r.mean(),mean_predicted=a[mask,j].mean(),mean_observed=y[mask,j].mean()))
            if sub=='all_external':
                for key in sorted(set(gr)):
                    ix=gr==key
                    if ix.sum()<3:continue
                    group_summary.append(dict(**keys,study=key,n=ix.sum(),**{k:v[ix].mean() for k,v in err.items()}))
            predictions.append(dict(**keys,n=mask.sum(),**{m:e.mean() for m,e in err.items()}))
df=pd.DataFrame(overall)
primary=df.comparator.eq(BASE)&df.training.eq('leave_study_out')&df.population.eq('all_external')
assert primary.sum()==2
df.loc[primary,'holm_two_windows']=holm(df.loc[primary,'sign_flip_p'].values)
for key,rows in [('contrasts',df),('by_programme',prog),('inner_parameters',folds),('by_study',group_summary),('model_mae',predictions),('bias',diagnostic)]:
    d=pd.DataFrame(rows)
    assert not set(['patient_id','bag_id','primary_bag_id','pred'])&set(d.columns)
    d.to_csv(ROOT/(key+'.csv'),index=False,float_format='%.10g')
report=dict(sources=src,seed=SEED,bootstrap=B,penalty=PEN,ridge_alpha=ALPHA,programmes=mods,split_checks='passed',
    external_groups_per_window={str(k):int(v) for k,v in q[q.external].groupby('window').loco_group.nunique().items()},
    versions=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
(ROOT/'audit.json').write_text(json.dumps(report,indent=2))
print(pd.DataFrame(predictions).round(6).to_string(index=False))
print(df[primary].round(6).to_string(index=False))
print(pd.DataFrame(folds).round(4).to_string(index=False))
