#!/usr/bin/env python3
"""CPU-only audit of clinical response transfer, no patient-level outputs."""
import os
for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import math, json, ast, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from scipy.stats import rankdata

ROOT=Path('./workspace/v3_1')
MIL=ROOT/'corpus/mil_v3'
CK=ROOT/'checkpoints/p2_tristream_survival_v3_1'
SRC=ROOT/'scripts/training_v3_1/02_train_v3_1_tristream_survival.py'
OUT=Path(__file__).resolve().parent
PLAN=OUT/'analysis_plan.md'
assert PLAN.is_file()
SEED=20261214
NBOOT=5000

# Reuse just the numeric definitions from the frozen training program.
# Reading that source this way avoids importing the GPU and model loaders.
defs=['_summarize_virtual_delta','fit_preprocess_strict','fit_predict_binary_logreg',
      '_fit_platt_calibrator','_apply_platt','build_stream1_dataframe']
for node in ast.parse(SRC.read_text()).body:
    if isinstance(node,ast.FunctionDef) and node.name in defs:
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(SRC),'exec'),globals())
    elif isinstance(node,ast.AnnAssign) and node.target.id in ['HALLMARK_MODULES_V3','CAR_TARGET_TO_GENES']:
        globals()[node.target.id]=ast.literal_eval(node.value)
HALLMARK_ORDER_V3=tuple(HALLMARK_MODULES_V3)

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()

def paired_boot_auc(y, scores, weights):
    """All observations in a tie receive the identical half-win credit."""
    den=(weights@y)*(weights@(1-y))
    vals=[]
    for sc in scores.T:
        order=np.argsort(sc)
        starts=np.r_[0,np.where(np.diff(sc[order])>0)[0]+1]
        a=weights[:,order]*y[order]
        b=weights[:,order]*(1-y[order])
        a=np.add.reduceat(a,starts,axis=1)
        b=np.add.reduceat(b,starts,axis=1)
        num=(a*(np.cumsum(b,axis=1)-b*.5)).sum(1)
        vals.append(np.divide(num,den,out=np.full(len(den),np.nan),where=den>0))
    return np.stack(vals,1)
def ci(x): return np.nanpercentile(x,[2.5,97.5]).tolist()
def auc(y,s):return np.array([roc_auc_score(y,sc) for sc in s.T])
def sanity(y,s):
    assert np.allclose(auc(y,s),paired_boot_auc(y,s,np.ones((1,len(y))))[0],atol=1e-12)

def inputs():
    df=pd.read_parquet(MIL/'baseline_patients_v3.parquet')
    df=df.loc[df.responder_binary.isin([0,1])].reset_index(drop=True)
    assert df.patient_id.is_unique and df.primary_bag_id.is_unique and len(df)==439
    fmeta=json.loads((MIL/'loco_folds_v3.json').read_text())
    folds=fmeta['responder_folds']['folds']
    assert len(folds)==22
    Bcols=json.loads((MIL/'stream1_feature_names.json').read_text())['feature_names']
    # Prespecify clinical inputs in the original model. Verify that optional
    # variables satisfy the same 15-observation rule within EVERY fit set.
    B,bc=build_stream1_dataframe(df,Bcols,include_typed_branch_onehot=True)
    x=np.load(CK/'stream2_virtual_deltas.npz',allow_pickle=False)
    S=pd.DataFrame(x['features'],index=x['bag_ids'].astype(str)).loc[df.primary_bag_id].to_numpy(np.float32)
    feat=x['feature_names'].astype(str).tolist()
    assert S.shape==(439,33) and S[:,0].sum()==439 and S[:,1].sum()==119
    z=np.load(CK/'stream3_cellgemma_embeddings.npz',allow_pickle=False)
    em=[]
    for compartment in ('t','tum'):
        v=z[compartment+'_emb_flat'].astype(np.float32)
        p=z[compartment+'_indptr']
        em.append(np.stack([v[a:b].mean(axis=0) if b>a else np.zeros(v.shape[1],np.float32)
                            for a,b in zip(p[:-1],p[1:])]))
    E=pd.DataFrame(np.hstack(em),index=z['bag_ids'].astype(str)).loc[df.primary_bag_id].to_numpy(np.float32)
    gi={gene.upper():i for i,gene in enumerate(json.loads((ROOT/'data/processed/gene_vocab.json').read_text())['genes'])}
    index={r['bag_id']:r for r in map(json.loads,(MIL/'baseline_bags_index_v3.jsonl').read_text().splitlines())}
    rr=[]
    for i,row in df.iterrows():
        bid=row.primary_bag_id
        ix=index[bid]
        assert ix['patient_id']==row.patient_id and ix['cohort_id']==row.cohort_id
        assert ix['responder_binary']==row.responder_binary
        with np.load(MIL/'bags'/(bid+'.npz'),allow_pickle=False) as f:
            t=f['baseline_t_expr'] if S[i,0] else None
            tum=f['baseline_tumor_expr'] if S[i,1] else None
            assert bool(str(f['tumor_prompt_for_counterfactual'].item()).strip())==bool(S[i,1])
            v,names=_summarize_virtual_delta(t,tum,f['measured_mask'],f['clean_bio_mask'],gi,ix['car_target'])
            assert names==feat
            rr.append(v)
    R=np.stack(rr)
    assert np.array_equal(R[:,:2],S[:,:2])
    print('patient count and feature widths',len(df),B.shape[1],R.shape[1],S.shape[1],E.shape[1],flush=True)
    return df, folds, set(fmeta['sft_exposed_cohorts']), B, bc, E, R, S

def predict():
    df,folds,exposed,B,bc,E,R,S=inputs()
    pid={p:i for i,p in enumerate(df.patient_id)}
    y=df.responder_binary.to_numpy(np.int64)
    X={'B':B,'BS':np.hstack([B,S]),'BR':np.hstack([B,R]),'BRS':np.hstack([B,R,S])}
    names=[k+s for s in ('','E') for k in X]
    arms=['tuned','fixed']
    pred=np.full((len(y),len(arms),len(names)),np.nan)
    ext=np.zeros(len(y),bool)
    cutoff=[]
    for i,f in enumerate(folds):
        tr,va,te=[[pid[p] for p in f[k+'_patients']] for k in ('train','val','test')]
        tv=tr+va
        assert len(set(tv+te))==len(tv+te)
        assert set(df.iloc[te].loco_group)=={f['loco_group']} and f['loco_group'] not in set(df.iloc[tv].loco_group)
        assert set(df.iloc[te].cohort_id)=={f['test_cohort']}
        assert set(df.iloc[te].primary_bag_id)==set(f['test_bag_ids'])
        assert f['blind_external_loco']==(f['test_cohort'] not in exposed)
        assert np.isnan(pred[te]).all()
        ext[te]=f['blind_external_loco']
        cov=[k for k in ('prior_lines','baseline_ldh','baseline_crp','baseline_ferritin','tumor_burden','age') if k in df]
        for k in cov:
            incols=('cov_'+k) in bc
            n=np.isfinite(pd.to_numeric(df.iloc[tr][k],errors='coerce')).sum()
            cutoff.append((k,int(n)))
            assert bool(n>=15)==incols, (k,n,incols)
        # PCA does not depend on tabular variables. Compute once per split.
        def pca(a,b):
            aa,bb=fit_preprocess_strict(np.zeros((len(a),1),np.float32),np.zeros((len(b),1),np.float32),E[a],E[b],pca_k=16,seed=42+i)
            return aa[:,1:],bb[:,1:]
        earrays=(*pca(tr,va),*pca(tv,te))
        for k,raw in X.items():
            tab=(*fit_preprocess_strict(raw[tr],raw[va]),*fit_preprocess_strict(raw[tv],raw[te]))
            for augmented in [False,True]:
                j=names.index(k+('E' if augmented else ''))
                xf,xv,xall,xt=[np.hstack([a,b]) if augmented else a for a,b in zip(tab,earrays)]
                pred[te,0,j]=fit_predict_binary_logreg(xf,y[tr],xv,y[va],xall,xt,seed=42+i)
                clf=LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42+i)
                pred[te,1,j]=clf.fit(xall,y[tv]).predict_proba(xt)[:,1]
    assert np.isfinite(pred).all() and ext.sum()==262
    assert np.array_equal(ext,df.blind_external_loco)
    for mask in [np.ones(len(y),bool),ext]:
        print('all arms',int(mask.sum()),names,auc(y[mask],pred[mask,0]),flush=True)
    # Only after prediction compare to the official held-out scores.
    ref=pd.read_csv(CK/'oof_predictions_baseline.csv')
    ref=ref[ref.endpoint=='responder_binary']
    report={}
    for k,model in [('B','Stream1_Composition_LinearCox'),('BS','Stream1_2_Comp_VirtualDelta_LinearCox'),('BSE','Stream1_2_3_Full_LinearCox')]:
        rr=ref[ref.model==model].set_index('patient_id').loc[df.patient_id]
        assert np.array_equal(y,rr.y_true) and np.array_equal(ext,rr.blind_external_loco)
        q=pred[:,0,names.index(k)]
        report[k]={'max_prediction_abs_difference':float(np.max(abs(rr.pred.to_numpy()-q))),
                   'delta_all_auc':roc_auc_score(y,q)-roc_auc_score(y,rr.pred),
                   'delta_external_auc':roc_auc_score(y[ext],q[ext])-roc_auc_score(y[ext],rr.pred[ext])}
    print('replication check',report,flush=True)
    return df,names,arms,pred,y,ext,report,bc

def summarize(df,names,arms,pred,y0,ext,report,bcols):
    perf=[];comp=[];cohrows=[];omitted=[]
    rng=np.random.default_rng(SEED)
    for scope,mm in [('all',np.ones(len(y0),bool)),('external',ext)]:
        y=y0[mm];n=len(y);t=df[mm].reset_index(drop=True)
        g,u=pd.factorize(t.loco_group)
        jco=t.cohort_id.to_numpy()
        cohorts=sorted(set(jco))
        ngrp=len(u)
        patientW=rng.multinomial(n,np.repeat(1/n,n),size=NBOOT).astype(float)
        studyW=rng.multinomial(ngrp,np.repeat(1/ngrp,ngrp),size=NBOOT)[:,g].astype(float)
        print(scope,n,ngrp,len(cohorts),flush=True)
        for a,protocol in enumerate(arms):
            s=pred[mm,a,:];sanity(y,s)
            score=auc(y,s)
            def boot(w):
                return np.vstack([paired_boot_auc(y,s,w[j:j+250]) for j in range(0,NBOOT,250)])
            bp=boot(patientW);bg=boot(studyW)
            assert np.isfinite(bp).all()
            loo=np.stack([auc(y[g!=j],s[g!=j]) for j in range(ngrp)])
            macro=[];macro4=[]
            for c in cohorts:
                sub=jco==c
                if np.unique(y[sub]).size<2:continue
                au=auc(y[sub],s[sub])
                macro.append(au)
                if sub.sum()>=4: macro4.append(au)
                cohrows.append(dict(scope=scope,protocol=protocol,cohort=c,n=int(sub.sum()),**dict(zip(names,au))))
            macro=np.stack(macro);macro4=np.stack(macro4)
            mw=rng.multinomial(len(macro),np.repeat(1/len(macro),len(macro)),size=NBOOT)/len(macro)
            # Each two-class cohort here has its own study group.
            assert len(set(t.loc[t.cohort_id.isin([cc for cc in cohorts if len(set(y[jco==cc]))==2]),'loco_group']))==len(macro)
            for j,k in enumerate(names):
                lo,hi=ci(bp[:,j]);gl,gh=ci(bg[:,j])
                perf.append(dict(scope=scope,protocol=protocol,features=k,n=n,cohorts=len(cohorts),study_groups=ngrp,
                    n_two_class=len(macro),auroc=score[j],patient_low=lo,patient_high=hi,group_low=gl,group_high=gh,
                    mean_cohort_auroc=np.mean(macro[:,j]),mean_cohort_auroc_n4=np.mean(macro4[:,j]),
                    average_precision=average_precision_score(y,s[:,j]),brier=brier_score_loss(y,s[:,j])))
            for suffix in ('','E'):
                for left,right in [('BRS','BR'),('BS','BR'),('BS','B'),('BR','B'),('BRS','BS')]:
                    ln,rn=left+suffix,right+suffix
                    j,k=names.index(ln),names.index(rn)
                    pl,ph=ci(bp[:,j]-bp[:,k]);gl,gh=ci(bg[:,j]-bg[:,k])
                    macroD=macro[:,j]-macro[:,k]
                    ml,mh=ci(mw@macroD)
                    looD=loo[:,j]-loo[:,k]
                    for z,gg in enumerate(u):
                        omitted.append(dict(scope=scope,protocol=protocol,comparison=ln+' minus '+rn,excluded_group=gg,delta_auc=looD[z]))
                    comp.append(dict(scope=scope,protocol=protocol,comparison=ln+' minus '+rn,n=n,
                        delta_auc=score[j]-score[k],patient_low=pl,patient_high=ph,group_low=gl,group_high=gh,
                        group_boot_valid=int(np.isfinite(bg[:,j]-bg[:,k]).sum()),
                        mean_cohort_delta=macroD.mean(),mean_cohort_low=ml,mean_cohort_high=mh,
                        positive_cohorts=int((macroD>1e-12).sum()),tied_cohorts=int((abs(macroD)<=1e-12).sum()),
                        evaluable_cohorts=len(macroD),mean_cohort_delta_n4=np.mean(macro4[:,j]-macro4[:,k]),
                        min_delete_group=looD.min(),max_delete_group=looD.max(),
                        delta_brier=brier_score_loss(y,s[:,j])-brier_score_loss(y,s[:,k]),
                        meets_primary_rule=bool(gl>0 and pl>0 and macroD.mean()>0)))
    for path,rows in [('performance',perf),('paired_contrasts',comp),('cohort_auroc',cohrows),('deleted_study_groups',omitted)]:
        pd.DataFrame(rows).to_csv(OUT/(path+'.csv'),index=False)
    f=[SRC, MIL/'baseline_patients_v3.parquet',MIL/'loco_folds_v3.json',MIL/'stream1_feature_names.json',
       MIL/'baseline_bags_index_v3.jsonl',CK/'stream2_virtual_deltas.npz',CK/'stream3_cellgemma_embeddings.npz',
       CK/'oof_predictions_baseline.csv',PLAN,Path(__file__)]
    prov=dict(seed=SEED,draws=NBOOT,source_sha256={p.name:digest(p) for p in f},
              clinical_baseline_columns=bcols,official_replication=report,
              python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    (OUT/'audit.json').write_text(json.dumps(prov,indent=2)+'\n')
    print(pd.DataFrame(comp).query("comparison in ['BRS minus BR','BRSE minus BRE','BSE minus BE']").round(5).to_string(index=False))
if __name__=='__main__':
    summarize(*predict())

