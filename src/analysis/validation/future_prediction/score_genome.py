"""Frozen patient forecasts evaluated at every eligible measured gene, fixed cross-study kernel ridge.
Run on the original server. Only aggregate metrics are exported.
"""
import numpy as np,pandas as pd,sys,json
from pathlib import Path
from scipy.stats import spearmanr, wilcoxon
from scipy.spatial.distance import cdist
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'paired'))
from paired_data import M,V,read_data
from paired_eval import blocks,eligible,permute_index,summary,rng
a=np.load(W.parent/'future_expression/actual.npz',allow_pickle=False)
f=np.load(W/'predicted.npz',allow_pickle=False)
def matrix(z,key):
 m={(str(b),str(t)):x for b,t,x in zip(z['bags'],z['windows'],z[key])}
 assert len(m)==108 and all(len(v)==20273 for v in m.values())
 return m
actual=matrix(a,'expr');forecast=matrix(f,'change')
assert set(actual)==set(forecast)
g=read_data().query('external').reset_index(drop=True)
assert g.time_match.all() and len(g)==108
xx=[];yy=[];vv=[];msk=[]
for i,r in g.iterrows():
 key=(r.primary_bag_id,r.window)
 b=np.load(M/'bags'/f'{key[0]}.npz',allow_pickle=False)
 xx.append(b['baseline_t_expr']);msk.append(b['measured_mask']&b['clean_bio_mask'])
 yy.append(actual[key]);vv.append(forecast[key])
X,Y,D=[np.stack(k).astype(float) for k in [xx,yy,vv]]
M0=np.array(msk,dtype=bool)
genes=json.loads((V/'data/processed/gene_vocab.json').read_text())['genes']
prior=json.loads((V/'corpus/mean_delta_global/car_clinical_t.json').read_text())
Dom=np.array([prior.get(k,0) for k in genes])
assert X.shape==Y.shape==D.shape and np.isfinite(X+Y+D).all()
assert (X+D).min()>-1e-5
g['serial']=np.arange(len(g))
scores=[];comparisons=[];matching=[];pairs=[];studies=[];omission=[]
def ridge(inputs,Y0,groups):
 pred=np.zeros_like(Y0)
 for k in groups.unique():
  te=groups.eq(k).values;tr=~te
  ktr=0.;kte=0.
  for Z in inputs:
   center=Z[tr].mean(0)
   trX=Z[tr]-center;teX=Z[te]-center
   scale=np.mean((trX**2).sum(1))
   ktr+=(trX@trX.T)/scale
   kte+=(teX@trX.T)/scale
  ktr/=len(inputs);kte/=len(inputs)
  mu=Y0[tr].mean(0)
  pred[te]=mu+kte@np.linalg.solve(ktr+np.eye(tr.sum()),Y0[tr]-mu)
 return np.maximum(pred,0)
def compare(A,B):
 p=wilcoxon(A-B).pvalue if np.ptp(A-B)>1e-12 else 1
 return (*summary(B-A),int((A<B).sum()),p)
def assess(err,df,pm):
 d=np.diag(err);o=np.zeros(len(d));w=np.zeros(len(d));wt=np.zeros(len(d));top=np.zeros(len(d));chance=np.zeros(len(d))
 for ix in blocks(df):
  e=err[np.ix_(ix,ix)];n=len(ix)
  o[ix]=(e.sum(1)-d[ix])/(n-1);wt[ix]=n/(n-1)
  w[ix]=((e>d[ix,None]).sum(1)+.5*((e==d[ix,None]).sum(1)-1))/(n-1)
  top[ix]=(e.min(1)==d[ix])/(e==e.min(1,keepdims=True)).sum(1);chance[ix]=1/n
 dif=o-d;gain=dif.mean()
 null=gain-((err[np.arange(len(df))[None,:],pm]-d)*wt).mean(1)
 pv=(np.sum(abs(null)>=abs(gain)-1e-12)+1)/(len(null)+1)
 return [d.mean(),o.mean(),*summary(dif),pv,w.mean(),top.sum(),chance.sum()],dif
for window,ind in g.groupby('window').indices.items():
 frame=g.iloc[ind].copy().reset_index(drop=True)
 frame['localidx']=np.arange(len(frame))
 m=eligible(frame);s=m.localidx.values
 pm=permute_index(m)
 for mode in ('cohort_mask','common'):
  mask=M0[ind].copy()
  x=X[ind].copy();y=Y[ind].copy();d=D[ind].copy();dom=Dom.copy()
  if mode=='common':
   ok=mask.all(0)
   x=x[:,ok];y=y[:,ok];d=d[:,ok];dom=dom[ok];mask=mask[:,ok]
  preds={'full':np.maximum(0,x+d),'carry':x,'domain':np.maximum(0,x+dom)}
  if mode=='common':
   preds['ridge']=ridge([x],y,frame.loco_group)
   preds['augmented']=ridge([x,d],y,frame.loco_group)
  perf={};dist={}
  for name,z in preds.items():
   dif=(y-z)*mask
   n=mask.sum(1)
   rmse=np.sqrt((dif**2).sum(1)/n)
   mae=np.abs(dif).sum(1)/n
   corr=np.array([spearmanr((yt-xt)[mt],(zt-xt)[mt]).statistic if name!='carry' else np.nan for xt,yt,zt,mt in zip(x,y,z,mask)])
   post=np.array([spearmanr(yt[mt],zt[mt]).statistic for yt,zt,mt in zip(y,z,mask)])
   perf[name]={'mae':mae,'rmse':rmse,'mse':rmse**2,'change_rho':corr,'post_rho':post}
   for sub,j in [('all',np.arange(len(x))),('exchangeable',s)]:
    scores.append([window,mode,sub,name,len(j),n[j].min(),n[j].max(),*[u[j].mean() for u in perf[name].values()]])
   e=np.zeros((len(m),len(m)))
   for ix in blocks(m):
    same=mask[s[ix]];assert np.all(same==same[0])
    sel=same[0]
    e[np.ix_(ix,ix)]=cdist(y[s[ix]][:,sel],z[s[ix]][:,sel])/np.sqrt(sel.sum())
   v,patient=assess(e,m,pm)
   matching.append([window,mode,name,len(m),*v])
   dist[name]=e
   for cid,ix in m.groupby('cohort_id').indices.items():
    studies.append([window,mode,cid,name,len(ix),rmse[s[ix]].mean(),mae[s[ix]].mean(),corr[s[ix]].mean(),post[s[ix]].mean(),patient[ix].mean()])
    left=np.ones(len(m),bool);left[ix]=False
    omission.append([window,mode,name,cid,left.sum(),patient[left].mean()])
  for test,ref in [('full','carry'),('full','domain'),('full','ridge'),('augmented','ridge')]:
   if ref not in perf:continue
   for key in perf[test]:
    if key=='change_rho' and ref=='carry':continue
    aa,bb=perf[test][key],perf[ref][key]
    for sub,j in [('all',np.arange(len(aa))),('exchangeable',s)]:
     sign=-1 if 'rho' in key else 1
     comparisons.append([window,mode,sub,test,ref,key,len(j),aa[j].mean(),bb[j].mean(),*compare(sign*aa[j],sign*bb[j])])
   v,patient=assess(dist[test]-dist[ref],m,pm)
   pairs.append([window,mode,test,ref,len(m),*v[:6]])
for title,rows,header in [('genome_accuracy',scores,'window mask population model n genes_min genes_max mae rmse mse change_rho post_rho'),('genome_comparisons',comparisons,'window mask population model comparator metric n test_mean comparator_mean gain low high n_better nominal_p'),('genome_matching',matching,'window mask model n own other gain low high permutation_p win_fraction top1 random_expected'),('genome_specificity',pairs,'window mask model comparator n own_error_difference other_error_difference incremental_gain low high permutation_p'),('genome_cohorts',studies,'window mask cohort model n rmse mae change_rho post_rho matching_gain'),('genome_omission',omission,'window mask model excluded n gain')]:
 tab=pd.DataFrame(rows,columns=header.split())
 tab.to_csv(W/(title+'.csv'),index=False,float_format='%.10g')
 if title in ['genome_accuracy','genome_matching','genome_specificity']:
  print(tab[tab['mask'].eq('common')].round(6).to_string(index=False))
