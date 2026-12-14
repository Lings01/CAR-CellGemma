"""Post hoc bias diagnosis. Fixed comparator pairs, no outer selection.
For each study-group fold fit nonnegative amplitudes to minimise squared error on the other study groups only.
Use the same intercept (population mean shift, or zero) and regression-to-mean term with and without the frozen forecast.
"""
from pathlib import Path
import sys,json
import pandas as pd,numpy as np
from scipy.optimize import nnls
from scipy.stats import wilcoxon
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'paired'))
from paired_data import read_data,M
df=read_data().query("external").reset_index(drop=True)
def profiles(p,key):
 a=np.load(p,allow_pickle=False)
 z={(u,v):x for u,v,x in zip(a['bags'],a['windows'],a[key])}
 return np.stack([z[(r.primary_bag_id,r.window)] for _,r in df.iterrows()]).astype(float)
Y=profiles(out.parent/'future_expression/actual.npz','expr')
V=profiles(out/'predicted.npz','change')
A=[];B=[]
for _,r in df.iterrows():
 with np.load(M/'bags'/(r.primary_bag_id+'.npz')) as a:
  A.append(a['baseline_t_expr']);B.append(a['measured_mask']&a['clean_bio_mask'])
X=np.stack(A).astype(float);B=np.stack(B)
summary=[];per_group=[];params=[]
for win,ii in df.groupby('window').indices.items():
 ok=B[ii].all(0)
 h=df.iloc[ii]; yy=Y[ii][:,ok]; x=X[ii][:,ok];v=V[ii][:,ok]
 means=h.loco_group.values
 pred={'carry':x.copy(),'full':np.maximum(0,x+v)}
 for gid in np.unique(means):
  tr=means!=gid;te=~tr
  sw=np.array([1/np.sum(means==k) for k in means])[tr];sw/=sw.sum()
  shift=np.average(yy[tr]-x[tr],0,weights=sw)
  regress=np.average(x[tr],0,weights=sw)-x
  group_shift=np.broadcast_to(shift,x.shape)
  for name,zs in [('scaled',[v]),('simple',[group_shift,regress]),('simple_plus',[group_shift,regress,v])]:
   xx=np.array([(z[tr]*np.sqrt(sw[:,None])).ravel() for z in zs]).T
   true=((yy[tr]-x[tr])*np.sqrt(sw[:,None])).ravel()
   coefs,_=nnls(xx,true)
   outpred=x[te]+sum(z[te]*c for z,c in zip(zs,coefs))
   if name not in pred:pred[name]=np.zeros_like(x)
   pred[name][te]=np.maximum(0,outpred)
   params.append(dict(window=win,held_out=gid,model=name,n_train=tr.sum(),n_test=te.sum(),mean_shift=coefs[0] if name!='scaled' else 0,regression=coefs[1] if name!='scaled' else 0,simulation=coefs[-1] if name!='simple' else 0))
 for m,fn in [('RMSE',lambda z:np.sqrt((z**2).mean(1))),('MAE',lambda z:np.abs(z).mean(1))]:
  costs={k:fn(p-yy) for k,p in pred.items()}
  for k,c in [('full','carry'),('scaled','carry'),('simple','carry'),('simple_plus','simple'),('simple_plus','carry')]:
   gap=costs[c]-costs[k]
   gains=[]
   for gid in np.unique(means):
    mask=means==gid
    gains.append(gap[mask].mean())
    per_group.append(dict(window=win,group=gid,n=mask.sum(),metric=m,model=k,control=c,model_mean=costs[k][mask].mean(),comparator_mean=costs[c][mask].mean(),gain=gains[-1]))
   b=np.random.default_rng(20261214).choice(gains,(10000,len(gains))).mean(1)
   summary.append(dict(window=win,n=len(gap),genes=ok.sum(),groups=len(gains),metric=m,model=k,control=c,model_mean=costs[k].mean(),comparator_mean=costs[c].mean(),gain=gap.mean(),groups_better=sum(np.array(gains)>0),group_gain=np.mean(gains),group_lo=np.quantile(b,.025),group_hi=np.quantile(b,.975)))
for r,n in [(params,'weights'),(per_group,'groups'),(summary,'results')]:
 a=pd.DataFrame(r);a.to_csv(out/('calibration_'+n+'.csv'),index=False)
 if n=='results':print(a[a.metric=='RMSE'].round(5).to_string(index=False))
