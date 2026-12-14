"""Paired programme analysis. The input table is never exported; summaries carry no patient keys."""
import numpy as np,pandas as pd,json
from scipy.stats import spearmanr,rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from paired_data import ROOT,read_data,cols,five,allmods,CK
B=19999
rng=np.random.default_rng(20261214)
def summary(x,indices=None):
 x=np.array(x,dtype=float)
 if indices is None:indices=rng.integers(len(x),size=(5000,len(x)))
 return [x.mean(),*np.quantile(x[indices].mean(axis=1),[.025,.975])]
def blocks(df):
 return list(df.groupby('block',sort=True).indices.values())
def eligible(d):
 return d[d.groupby('block').patient_id.transform('size')>=2].copy().reset_index(drop=True)
def vals(x,nms=five):
 b=x[cols('base_hm_t_',nms)].to_numpy(float)
 y=x[cols('post_hm_t_',nms)].to_numpy(float)
 d=x[cols('vdelta_t_hm_',nms)].to_numpy(float)
 return b,y,d
def permute_index(df):
 ip=np.zeros((B,len(df)),np.int32)
 for ix in blocks(df):
  perm=np.argsort(rng.random((B,len(ix))),axis=1)
  ip[:,ix]=ix[perm]
 return ip
def test(x,forecast,measured,perm=None):
 err=np.mean(abs(measured[:,None,:]-forecast[None,:,:]),axis=2)
 diag=np.diag(err)
 other=np.zeros(len(x)); weights=np.zeros(len(x));win=np.zeros(len(x))
 for ii in blocks(x):
  tab=err[np.ix_(ii,ii)]
  other[ii]=(tab.sum(1)-diag[ii])/(len(ii)-1)
  win[ii]=((tab>diag[ii,None]).sum(1)+0.5*((tab==diag[ii,None]).sum(1)-1))/(len(ii)-1)
  weights[ii]=len(ii)/(len(ii)-1)
 gap=other-diag
 obs=gap.mean()
 stats=dict(own=diag.mean(),other=other.mean(),gain=obs,win=win.mean(),n=len(x),cohorts=x.cohort_id.nunique(),blocks=x.block.nunique())
 stats.update(zip(['average','lo','hi'],summary(gap)))
 if perm is not None:
  diffs=err[np.arange(len(x))[None,:],perm]-diag[None,:]
  null=obs-(diffs*weights).mean(1)
  stats.update(p=(np.sum(abs(null)>=abs(obs)-1e-12)+1)/(B+1),null_low=np.quantile(null,.025),null_high=np.quantile(null,.975))
  assert abs(null.mean())<.01
 return stats,diag,other,win
def get_classic(frame,mods):
 # Fit within a window using every other study group; only baseline features are available at prediction.
 b,y,v=vals(frame,mods)
 carry=b.copy(); ridge=np.zeros_like(y); mean=np.zeros_like(y)
 inp=np.column_stack([b,pd.get_dummies(frame[['baseline_timepoint','baseline_compartment_type']].astype(str)).to_numpy(dtype=float)])
 for key in frame.loco_group.unique():
  te=(frame.loco_group==key).to_numpy()
  tr=(~te)&np.isfinite(inp).all(1)&np.isfinite(y).all(1)
  assert not set(frame[te].patient_id)&set(frame[tr].patient_id)
  assert not set(frame[te].cohort_id)&set(frame[tr].cohort_id)
  model=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(inp[tr],y[tr])
  ridge[te]=model.predict(inp[te]);mean[te]=y[tr].mean(0)
 dom=b+frame[cols('domain_',mods)].to_numpy(float)
 # Additional sensitivity: train on the eligible nonexternal pairs only.
 external=frame.external.to_numpy(bool)
 internal=(~external)&(~frame.loco_group.isin(frame.loc[external,'loco_group']).to_numpy())
 assert internal.sum()>10
 intreg=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(inp[internal],y[internal])
 extra=intreg.predict(inp);fixedmean=np.repeat(y[internal].mean(0,keepdims=True),len(y),axis=0)
 for a,k in [(extra,'internal_ridge'),(fixedmean,'internal_mean'),(carry,'carry'),(ridge,'ridge'),(mean,'mean'),(dom,'domain')]:
  frame[cols(k+'_',mods)]=a
 return frame
def rho_ci(x,y):
 ok=np.isfinite(x)&np.isfinite(y); x=x[ok];y=y[ok]
 v=spearmanr(x,y).statistic
 j=rng.integers(len(x),size=(4000,len(x)))
 a=rankdata(x[j],axis=1);b=rankdata(y[j],axis=1)
 a=a-a.mean(1)[:,None];b=b-b.mean(1)[:,None]
 rr=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
 return [v,*np.nanquantile(rr,[.025,.975])]
def masks(x):
 return {'external':x.external,'all_including_internal':x.external|~x.external,'internal':~x.external,
         'same_compartment':x.external&x.same_compartment_pair,
         'product_to_blood':x.external&(x.baseline_timepoint=='infusion')&(x.post_compartment_type=='PBMC'),
         'exclude_mixed_cohorts':x.external&~x.cohort_id.isin(['GSE261235','GSE324824']),'exclude_nk_prompt':x.external&~x.dominant.str.contains('NK',na=False), 'T20':x.external&x.minT.ge(20),'T50':x.external&x.minT.ge(50),'CAR_T':x.external&x.modality.eq('CAR_T')}
def run():
 q=read_data()
 scores=[];programmes=[];cohorts=[];sens=[];bench=[];flow=[];leave=[];all_cross=[]; anonymized=[]
 full=q.time_match.all()
 for win,f in q.groupby('window',sort=False):
  if win=='d28' and not full:continue
  assert f.patient_id.is_unique
  frames=[(win,f.copy())]
  if win=='d28':
   z=np.load(CK,allow_pickle=False);orig=pd.DataFrame(z['features'],index=z['bag_ids'],columns=z['feature_names'])
   qq=f.copy();qq[cols('vdelta_t_hm_',allmods)]=orig.loc[qq.primary_bag_id,cols('vdelta_t_hm_',allmods)].values
   frames.append(('early_forecast_vs_d28',qq))
  for period,frame in frames:
   frame=get_classic(frame,five)
   for population,mask in masks(frame).items():
    entire=frame[mask].copy().reset_index(drop=True)
    rng.bit_generator.state=np.random.default_rng(20261214).bit_generator.state
    x=eligible(entire)
    if len(x)<2:continue
    bs=permute_index(x)
    b,y,v=vals(x)
    assert np.isfinite([b,y,v]).all()
    info={'window':period,'set':population,'all_n':len(entire),'all_cohorts':entire.cohort_id.nunique()}
    for endpoint,pr,tr in [('change',v,y-b),('follow_up',b+v,y),('baseline_only',b,y),('ridge',x[cols('ridge_',five)].values,y)]:
     st,matched,incorrect,winrate=test(x,pr,tr,bs)
     sens.append(dict(info,endpoint=endpoint,**st))
     if population!='external':continue
     scores.append(dict(info,endpoint=endpoint,**st))
     if endpoint=='follow_up' and period!='early_forecast_vs_d28':
      assert x.patient_id.is_unique
      for ii in np.random.default_rng(274).permutation(len(x)):
       anonymized.append({'window':period,'matched_mae':matched[ii],'mean_mismatched_mae':incorrect[ii],'mae_reduction':incorrect[ii]-matched[ii]})
     for cid,ix in x.groupby('cohort_id').indices.items():
      lab=np.ones(len(x),bool);lab[ix]=False
      cohorts.append(dict(window=period,endpoint=endpoint,cohort=cid,n=len(ix),own=matched[ix].mean(),other=incorrect[ix].mean(),win=winrate[ix].mean(),gain=(incorrect[ix]-matched[ix]).mean()))
      leave.append(dict(window=period,endpoint=endpoint,omit=cid,n=lab.sum(),gain=(incorrect[lab]-matched[lab]).mean()))
     valsc=pd.DataFrame({'cohort':x.cohort_id,'gain':incorrect-matched}).groupby('cohort').gain.mean().values
     avg,lo,hi=summary(valsc)
     sens.append(dict(info,endpoint=endpoint,**{**st,'gain':avg,'average':avg,'lo':lo,'hi':hi,'p':np.nan,'null_low':np.nan,'null_high':np.nan,'own':np.nan,'other':np.nan,'win':np.nan})|{'set':'equal_cohort_weight'})
    if population!='external':continue
    b15,y15,v15=vals(x,allmods)
    if np.isfinite([b15,y15,v15]).all():
     for ep,pr,tr in [('follow_up',b15+v15,y15),('change',v15,y15-b15)]:
      st,*_=test(x,pr,tr,bs);sens.append({**info,'set':'all15','endpoint':ep,**st})
    for m,sub in [('exchangeable',x),('all_external',entire)]:
     b,y,v=vals(sub)
     own=np.abs(b+v-y).mean(1)
     for method in ['carry','domain','ridge','mean','internal_ridge','internal_mean']:
      fcast=sub[cols(method+'_',five)].values
      other=np.abs(fcast-y).mean(1)
      md,lo,hi=summary(other-own)
      bench.append(dict(window=period,set=m,comparator=method,n=len(own),cohorts=sub.cohort_id.nunique(),model_mae=own.mean(),comparator_mae=other.mean(),gain=md,lo=lo,hi=hi,better=sum(own<other)))
     for j,mod in enumerate(five):
      dy=y[:,j]-b[:,j]; pred=b[:,j]+v[:,j]
      use=(dy!=0)
      directional=(np.sign(v[use,j])==np.sign(dy[use]))
      prho,rlo,rhi=rho_ci(v[:,j],dy); yrho,ylo,yhi=rho_ci(pred,y[:,j])
      avg,lo,hi=summary(directional.astype(float))
      mae,mlo,mhi=summary(abs(v[:,j]-dy))
      item=dict(window=period,set=m,programme=mod,n=len(y),predicted_mean_change=v[:,j].mean(),observed_mean_change=dy.mean(),mae=mae,mae_lo=mlo,mae_hi=mhi,carry_mae=abs(dy).mean(),direction=avg,direction_lo=lo,direction_hi=hi,correct=int(directional.sum()),n_direction=int(use.sum()),change_rho=prho,change_lo=rlo,change_hi=rhi,post_rho=yrho,post_lo=ylo,post_hi=yhi)
      if m=='exchangeable':
       for typ,s,t in [('change',v[:,j],dy),('post',pred,y[:,j])]:
        st,*_=test(sub,s[:,None],t[:,None],bs)
        item.update({typ+'_'+kk:st[kk] for kk in ['p','gain','lo','hi','win']})
      programmes.append(item)
     if m=='all_external':
      for cid,ix in sub.groupby('cohort_id').indices.items():
       for j,mod in enumerate(five):
        all_cross.append(dict(window=period,cohort=cid,n=len(ix),programme=mod,mean_pred=v[ix,j].mean(),mean_obs=(y[ix,j]-b[ix,j]).mean(),mae=abs(y[ix,j]-b[ix,j]-v[ix,j]).mean()))
 def holm(p):
  p=np.asarray(p)
  order=np.argsort(p)
  qt=np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))
  return np.minimum(1,qt[np.argsort(order)])
 sf=pd.DataFrame(scores); pf=pd.DataFrame(programmes)
 ix=(sf.endpoint=='follow_up')&(sf.window!='early_forecast_vs_d28')
 if ix.sum()==2:sf.loc[ix,'primary_holm']=holm(sf.loc[ix,'p'])
 ix=(pf.set=='exchangeable')&(pf.window!='early_forecast_vs_d28')
 if ix.sum()==10:
  for e in ['post','change']:pf.loc[ix,e+'_holm']=holm(pf.loc[ix,e+'_p'])
 for t,n in [(anonymized,'paired_errors'),(sf,'matching'),(pf,'programmes'),(sens,'sensitivity'),(bench,'comparators'),(cohorts,'cohorts'),(leave,'leave_one_out'),(all_cross,'cohort_programmes')]:
  pd.DataFrame(t).to_csv(ROOT/(n+'.csv'),index=False,float_format='%.10g')
 assert not sf[['own','other','gain','win']].isna().any().any()
 print(sf.round(5).to_string(index=False))
 print(pd.DataFrame(bench).round(4).to_string(index=False))
 print(pf[pf.set.eq('exchangeable')][['window','programme','n','direction','change_rho','post_rho','change_gain','post_gain','post_p']].round(4).to_string(index=False))
if __name__=='__main__': run()
