"""Audit the pair key and score definitions. All patient-level fields remain on the original server."""
from pathlib import Path
import ast,hashlib,json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
V=Path('./workspace/v3_1')
M=V/'corpus/mil_v3'
T=V/'scripts/training_v3_1'
CK=V/'checkpoints/p2_tristream_survival_v3_1/stream2_virtual_deltas.npz'
SRC=T/'02_train_v3_1_tristream_survival.py'
CORE=V/'scripts/pipeline_v3_1_patched/v3_1_corpus_core.py'
def defs(p):
 for x in ast.parse(p.read_text()).body:
  if isinstance(x,ast.AnnAssign) and getattr(x.target,'id',None)=='HALLMARK_MODULES_V3':
   return ast.literal_eval(x.value)
 raise RuntimeError('program definitions unavailable')
G=defs(SRC)
five=['cytotoxicity','exhaustion','glycolysis','oxphos_mitochondrial','proliferation']
allmods=list(G)
scopes=['cohort_id','baseline_timepoint','baseline_compartment_type','post_compartment_type']
def cols(pref,mods):return [pref+k for k in mods]
def read_data():
 lm=pd.read_csv(M/'landmark_dynamic_patients_v3.csv')
 meta=pd.DataFrame(json.loads(z) for z in open(M/'baseline_bags_index_v3.jsonl'))
 z=np.load(CK,allow_pickle=False)
 sc=pd.DataFrame(z['features'].astype(float),index=z['bag_ids'],columns=z['feature_names'])
 assert sc.index.is_unique and meta.bag_id.is_unique and set(meta.bag_id)==set(sc.index)
 assert not lm.duplicated(['patient_id','landmark_timepoint']).any()
 cf=pd.DataFrame(index=lm.index)
 assert all(set(defs(CORE)[k])==set(G[k]) for k in G)
 vocab=json.loads((V/'data/processed/gene_vocab.json').read_text())
 gs=[g.upper() for g in vocab['genes']]; idx={g:i for i,g in enumerate(gs)}
 md=json.loads((V/'corpus/mean_delta_global/car_clinical_t.json').read_text())
 shift=np.array([md.get(g,0) for g in gs],float)
 row=lm.merge(meta[['patient_id','cohort_id','baseline_branch','compartment_type','modality','bag_id']],how='left',left_on=['patient_id','cohort_id','primary_bag_id','baseline_timepoint','baseline_compartment_type'],right_on=['patient_id','cohort_id','bag_id','baseline_branch','compartment_type'],validate='m:1').join(sc,on='primary_bag_id')
 row['n_base']=np.rint(np.expm1(row.base_log1p_n_t_cells)).astype(int)
 row['n_post']=np.rint(np.expm1(row.post_log1p_n_t_cells)).astype(int)
 row['minT']=np.minimum(row.n_base,row.n_post)
 row['block']=row[scopes].astype(str).agg('|'.join,axis=1)
 row['external']=row.blind_external_loco.astype(bool)
 row['window']=row.landmark_timepoint
 row['reason']=np.select([row.bag_id.isna(),row.minT.eq(0),~row.vdelta_has_t.eq(1),row[cols('post_hm_t_',five)+cols('base_hm_t_',five)+cols('vdelta_t_hm_',five)].isna().any(axis=1)],['no matched baseline input','no T cells at one or both times','no T profile','incomplete programmes'],'eligible')
 exposed=set(json.loads((M/'loco_folds_v3.json').read_text())['sft_exposed_cohorts'])
 assert not set(row.loc[row.external,'cohort_id']) & exposed
 assert row.loc[row.primary_bag_id.notna(),'bag_id'].notna().all()
 prog=[]; maxerr=0;counts=[]
 for i,r in row.iterrows():
  if r.reason!='eligible':continue
  with np.load(M/'bags'/f'{r.bag_id}.npz',allow_pickle=False) as b:
   x=b['baseline_t_expr']; mask=b['measured_mask'].astype(bool); cmask=b['clean_bio_mask'].astype(bool)
   h=str(b['t_prompt_for_counterfactual'].item()).split('\n\nSource:')[0]
   assert ('transition: '+r.baseline_timepoint+' to early_post;') in h
   row.at[i,'dominant']=str(b['t_dominant_cell_type'].item())
   for name,genes in G.items():
    inds=np.array([idx[g] for g in genes if g in idx and mask[idx[g]]],int)
    if not len(inds) or not cmask[inds].all():
     if name in five:raise ValueError('unequal measured genes for '+name)
     row.at[i,'vdelta_t_hm_'+name]=np.nan
     continue
    xb=float(r['base_hm_t_'+name]); yp=float(r['post_hm_t_'+name]); dy=float(r['delta_obs_hm_t_'+name])
    assert abs(yp-xb-dy)<1.1e-6
    maxerr=max(maxerr,abs(xb-np.mean(x[inds].astype(float))))
    row.at[i,'domain_'+name]=np.mean(np.maximum(-x[inds],shift[inds]))
    counts.append([r.cohort_id,name,len(inds),len(genes)])
 assert maxerr < 3e-6,maxerr
 if (ROOT/'time_matched.npz').exists():
  raw=np.load(ROOT/'time_matched.npz',allow_pickle=False)
  df=pd.DataFrame(raw['delta'],index=raw['bags'],columns=cols('vdelta_t_hm_',allmods))
  assert df.index.is_unique
  selected=row.reason.eq('eligible')&row.window.eq('d28')
  assert set(row.loc[selected,'primary_bag_id'])==set(df.index)
  row.loc[selected,df.columns]=df.loc[row.loc[selected,'primary_bag_id']].values
  row['time_match']=True
 else:
  row['time_match']=row.window.eq('early_post')
 out=row.groupby(['window','external','reason'],dropna=False).agg(pairs=('patient_id','size'),patients=('patient_id','nunique'),cohorts=('cohort_id','nunique')).reset_index()
 out.to_csv(ROOT/'eligibility.csv',index=False)
 row.groupby(['window','external']+scopes+['reason'],dropna=False).size().reset_index(name='pairs').to_csv(ROOT/'pair_counts.csv',index=False)
 pd.DataFrame(counts,columns=['cohort','programme','measured','defined']).drop_duplicates().to_csv(ROOT/'programme_coverage.csv',index=False)
 info={'total_pairs':len(row),'patients':row.patient_id.nunique(),'cohorts':row.cohort_id.nunique(),'matched_inputs':int(row.bag_id.notna().sum()),'unique_eligible_patients':row.loc[row.reason=='eligible','patient_id'].nunique(),'verified_max_abs_error':maxerr,'training_exposure_overlap_external':0,'d28_new_forecast':bool(row.time_match.all()),'files':{str(f.relative_to(V)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [CK,M/'baseline_bags_index_v3.jsonl',M/'landmark_dynamic_patients_v3.csv',SRC,CORE]}}
 print(out.to_string(index=False),info,flush=True)
 (ROOT/'provenance.json').write_text(json.dumps(info,indent=2))
 return row[row.reason.eq('eligible')].reset_index(drop=True)
if __name__=='__main__':
 r=read_data()
 print(r.groupby(['external','window','modality']).size())
