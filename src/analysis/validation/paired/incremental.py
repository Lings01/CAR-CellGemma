"""Exploratory comparators fixed after inspecting the initial results.
No change to frozen model weights or to the primary matched test. One forecast per window and patient.
"""
from paired_eval import *
from scipy.stats import wilcoxon
import json
q=read_data()
assert q.time_match.all()
agg=[];extra=[];boost=[];both=[];oracle=[]
for win,g in q.groupby('window'):
 g=g.reset_index(drop=True)
 b,y,v=vals(g); p=b+v
 inp=np.column_stack([b,pd.get_dummies(g[['baseline_timepoint','baseline_compartment_type']].astype(str)).astype(float).values])
 inputs={'baseline':inp,'augmented':np.c_[inp,v]}
 for train in ['leave_study_out','internal_only']:
  preds={k:np.zeros_like(y) for k in inputs}
  for key in g.loc[g.external,'loco_group'].unique():
   te=g.loco_group.eq(key).values&g.external.values
   mask=~g.loco_group.eq(key).values
   if train=='internal_only':mask&=(~g.external.values)&(~g.loco_group.isin(g.loc[g.external,'loco_group']).values)
   assert not set(g.patient_id[te])&set(g.patient_id[mask])
   for model,features in inputs.items():
    preds[model][te]=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(features[mask],y[mask]).predict(features[te])
  g['serial']=np.arange(len(g))
  for sub,a in [('all_external',g[g.external].copy()),('exchangeable',eligible(g[g.external]))]:
   ii=a.serial.values; n=len(ii)
   e={k:abs(arr[ii]-y[ii]).mean(1) for k,arr in preds.items()}
   gap=e['baseline']-e['augmented']
   point,lo,hi=summary(gap)
   agg.append([win,train,sub,n,e['baseline'].mean(),e['augmented'].mean(),point,lo,hi,int((gap>0).sum()),wilcoxon(gap).pvalue])
   if sub!='exchangeable':continue
   bs=permute_index(a)
   st={}
   for label,arr in [('model',p),('carry',b),*preds.items()]:
    stats,diag,other,_=test(a,arr[ii],y[ii],bs)
    st[label]=other-diag
    extra.append([win,train,label,n,stats['own'],stats['other'],stats['gain'],stats['p']])
   for k,l in [('model','carry'),('model','baseline'),('augmented','baseline')]:
    boost.append([win,train,k,l,n,*summary(st[k]-st[l])])
   if train=='leave_study_out':
    for cid,ix in a.groupby('cohort_id').indices.items():
     for k,arr in [('model',p),('carry',b),*preds.items()]:
      sel=ii[ix]
      both.append([win,cid,k,len(sel),np.abs(arr[sel]-y[sel]).mean(),st[k][ix].mean()])
    # Remove any within-block constant offset by subtracting each patient's mean of peers' errors.
    # Uses follow-up measurements of peers and is descriptive only.
    for k,arr in [('model',p),('carry',b),*preds.items()]:
     dif=arr[ii]-y[ii]; err=np.zeros_like(dif)
     for ix in blocks(a):
      err[ix]=dif[ix]-(dif[ix].sum(axis=0)-dif[ix])/(len(ix)-1)
     oracle.append([win,k,n,np.abs(dif).mean(),np.abs(err).mean()])
for name,rows,cols0 in [('incremental',agg,'window training set n baseline_mae augmented_mae gain lo hi improved P_nominal'),('incremental_matching',extra,'window training forecast n own other gain P_nominal'),('advantage_over_carry',boost,'window training model comparator n differential_gain lo hi'),('cohort_by_model',both,'window cohort model n mae match_gain'),('peer_offset_diagnostic',oracle,'window model n original_mae peer_adjusted_mae')]:
 f=pd.DataFrame(rows,columns=cols0.split());f.to_csv(ROOT/(name+'.csv'),index=False,float_format='%.10g')
 if name in ('incremental','advantage_over_carry'):print(f.round(5).to_string(index=False))
