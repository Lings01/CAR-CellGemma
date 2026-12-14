"""Independent calibration challenge. Scores are exploratory: the cohorts have been used in earlier tests.
Withhold every external study from fitting; compare against a group-held-out refit on the identical set of common genes.
The two baseline terms and the simulated delta have global non-negative weights.
"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from itertools import product
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'paired'))
from paired_data import read_data,M
from paired_eval import eligible,blocks,permute_index,summary
def read(paths,key):
 z={}
 for path in paths:
  a=np.load(path,allow_pickle=False)
  for b,w,m in zip(a['bags'],a['windows'],a[key]):
   assert (b,w) not in z
   z[(b,w)]=m
 return z
act=read([P.parent/k/'actual.npz' for k in ['future_expression','independent_expression']],'expr')
pre=read([P/'predicted.npz',P.parent/'independent_prediction'/'predicted.npz'],'change')
assert set(act)==set(pre) and len(act)==232
D=read_data()
xl=[];yl=[];dl=[];ml=[]
for r in D.itertuples():
 with np.load(M/'bags'/(r.primary_bag_id+'.npz')) as a:
  xl.append(a['baseline_t_expr']);ml.append(a['measured_mask']&a['clean_bio_mask'])
  yl.append(act[r.primary_bag_id,r.window]);dl.append(pre[r.primary_bag_id,r.window])
X,Y,V=map(lambda z:np.stack(z).astype(float),[xl,yl,dl])
mask=np.stack(ml).astype(bool)
assert np.isfinite(X+Y+V).all()
A=[];F=[];CO=[];MCH=[];EX=[];QA=[]
def calc(E,sub,ip):
 t=np.diag(E);avg=t.copy();avg[:]=np.nan;W=t.copy()
 for ix in blocks(sub):
  u=E[np.ix_(ix,ix)]
  avg[ix]=(u.sum(1)-t[ix])/(len(ix)-1);W[ix]=len(ix)/(len(ix)-1)
 gap=avg-t
 result=gap.mean()
 null=result-((E[np.arange(len(sub))[None,:],ip]-t)*W).mean(1)
 return [t.mean(),avg.mean(),*summary(gap), (np.sum(abs(null)>=abs(result)-1e-12)+1)/(len(null)+1)]
for win,ii in D.groupby('window').indices.items():
 df=D.iloc[ii].copy().reset_index(drop=True)
 te=df.external.values; tr=(~te)&(~df.loco_group.isin(D.loc[D.external,'loco_group'])).values
 assert not set(df.loco_group[tr])&set(df.loco_group[te])
 assert not set(df.patient_id[tr])&set(df.patient_id[te])
 assert len(df[tr])>10
 genes=mask[ii][tr|te].all(0)
 assert genes.sum()>5000,genes.sum()
 x=X[ii][:,genes]; y=Y[ii][:,genes]; d=V[ii][:,genes]
 group=df.loco_group.values
 ext=df[te].copy().reset_index(drop=True);ext['serial']=np.arange(len(ext))
 match=eligible(ext);sid=match.serial.values
 ip=permute_index(match)
 for train in ['internal_only','leave_study_out']:
  pred={'carry':x.copy(),'full':np.maximum(x+d,0)}
  amp=np.zeros(len(x))
  for label in (['all_external'] if train=='internal_only' else np.unique(group[te])):
   trainidx=tr if train=='internal_only' else te & (group!=label)
   testidx=te if train=='internal_only' else te & (group==label)
   gs=group[trainidx]
   assert not set(group[trainidx])&set(group[testidx])
   w=np.array([1/np.sum(gs==k) for k in gs]);w/=w.sum()
   mu=np.average(x[trainidx],0,weights=w)
   av=np.average(y[trainidx]-x[trainidx],0,weights=w)
   reg=mu-x
   shift=np.broadcast_to(av,x.shape)
   for model,features in [('scaled',[d]),('simple',[shift,reg]),('plus',[shift,reg,d])]:
    a=np.array([(z[trainidx]*np.sqrt(w[:,None])).ravel() for z in features]).T
    b=((y[trainidx]-x[trainidx])*np.sqrt(w[:,None])).ravel()
    coef,_=nnls(a,b)
    if model=='plus':amp[testidx]=coef[-1]
    if model not in pred:pred[model]=np.zeros_like(x)
    pred[model][testidx]=np.maximum(0,x[testidx]+sum(z[testidx]*c for z,c in zip(features,coef)))
    F.append([win,train,label,model,trainidx.sum(),len(np.unique(gs)),genes.sum(),coef[0] if model!='scaled' else 0,coef[1] if model!='scaled' else 0,coef[-1] if model!='simple' else 0])
  e={}; ytest=y[te];dx=d[te];alpha=amp[te];xt=x[te]
  for name,m in pred.items():
   p=m[te];dif=p-ytest
   e[name]={'rmse':np.sqrt(np.mean(dif**2,1)),'mae':np.mean(abs(dif),1)}
   c=np.array([spearmanr(a-x0,b-x0).statistic for a,b,x0 in zip(p,ytest,xt)]) if name!='carry' else np.full(len(p),np.nan)
   A.append([win,train,name,len(p),genes.sum(),len(np.unique(group[te])),np.mean(e[name]['rmse']),np.mean(e[name]['mae']),c.mean()])
  for metric in ['rmse','mae']:
   for model,ref in [('plus','simple'),('scaled','carry'),('full','carry'),('simple','carry')]:
    diff=e[ref][metric]-e[model][metric]
    gc=[]
    for gid,ix in ext.groupby('loco_group').indices.items():
     gc.append(diff[ix].mean())
     CO.append([win,train,model,ref,metric,gid,len(ix),e[model][metric][ix].mean(),e[ref][metric][ix].mean(),gc[-1]])
    signs=np.array(list(product([-1,1],repeat=len(gc))))
    p0=np.mean(abs((signs*np.asarray(gc)).mean(1))>=abs(np.mean(gc))-1e-12)
    EX.append([win,train,model,ref,metric,len(diff),len(gc),*summary(diff),*summary(gc),sum(np.array(gc)>0),p0])
  err={}
  for k in ['plus','simple','full','carry']:
   z=pred[k][te][sid]
   err[k]=cdist(ytest[sid],z)/np.sqrt(genes.sum())
  err['plus_minus_simple']=err['plus']-err['simple']
  for k,t in err.items():MCH.append([win,train,k,len(match),*calc(t,match,ip)])
  # Hold the recipient's baseline and the fitted baseline terms fixed and swap ONLY the simulated component.
  base=pred['plus'][te].copy()
  swap=np.zeros_like(err['plus'])
  for ix in blocks(match):
   ids=sid[ix]
   # Reconstruct the untruncated linear combination for each recipient before adding the swapped simulation.
   for j,t in zip(ix,ids):
    iorig=np.flatnonzero(te)[t]
    take=tr if train=='internal_only' else te&(group!=group[iorig])
    gs=group[take];w=np.array([1/np.sum(gs==k) for k in gs]);w/=w.sum()
    mu=np.average(x[take],0,weights=w);av=np.average(y[take]-x[take],0,weights=w)
    lab='all_external' if train=='internal_only' else group[iorig]
    c1,c2,c3=next(z[-3:] for z in F if z[:4]==[win,train,lab,'plus'])
    z=np.maximum(0,xt[t]+c1*av+c2*(mu-xt[t])+c3*dx[ids])
    swap[j,ix]=np.sqrt(np.mean((z-ytest[t])**2,1))
  assert np.max(abs(np.diag(swap)-np.diag(err['plus'])))<1e-6
  MCH.append([win,train,'swap_simulation_only',len(match),*calc(swap,match,ip)])
for title,rows,cols in [('absolute',A,'window training model n genes studies rmse mae change_rho'),('coefs',F,'window training held_out model n_train train_groups genes shift regression simulation'),('contrasts',EX,'window training model comparator metric n studies gain lo hi study_gain study_lo study_hi studies_better sign_flip_p'),('by_study',CO,'window training model comparator metric study n mae_or_rmse comparator_error gain'),('specificity',MCH,'window training model n matched mismatched gain lo hi p_permutation')]:
 t=pd.DataFrame(rows,columns=cols.split())
 t.to_csv(P/('transfer_'+title+'.csv'),index=False,float_format='%.10g')
 if title in ['absolute','contrasts','specificity']:print(t[(t.training=='internal_only')].round(6).to_string(index=False))
