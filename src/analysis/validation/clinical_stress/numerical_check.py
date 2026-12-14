from clinical_stress import *
from threadpoolctl import threadpool_limits
df=pd.read_parquet(MIL/'baseline_patients_v3.parquet')
folds=json.loads((MIL/'loco_folds_v3.json').read_text())['responder_folds']['folds']
Bcols=json.loads((MIL/'stream1_feature_names.json').read_text())['feature_names']
B,bc=build_stream1_dataframe(df,Bcols,True)
pid={p:i for i,p in enumerate(df.patient_id)}
y=df.responder_binary.to_numpy(np.int64)
fref=pd.read_csv(CK/'oof_predictions_baseline.csv')
fref=fref[(fref.endpoint=='responder_binary')&(fref.model=='Stream1_Composition_LinearCox')].set_index('patient_id')
for nt in [1,2,4,8]:
 with threadpool_limits(limits=nt):
    max_diff=0.0
    count=0
    bad=[]
    for i,f in enumerate(folds):
        tr,va,te=[[pid[p] for p in f[k+'_patients']] for k in ('train','val','test')]
        tv=tr+va
        xf,xv=fit_preprocess_strict(B[tr],B[va])
        xall,xt=fit_preprocess_strict(B[tv],B[te])
        out=fit_predict_binary_logreg(xf,y[tr],xv,y[va],xall,xt,seed=42+i)
        delta=np.abs(fref.loc[f['test_patients'],'pred'].to_numpy()-out)
        max_diff=max(max_diff,float(delta.max()))
        count+=int((delta>1e-8).sum())
        if delta.max()>0.001:bad.append((f['test_cohort'],int((delta>0.001).sum())))
    print(nt,max_diff,count,bad)
    if max_diff<1e-6:break

