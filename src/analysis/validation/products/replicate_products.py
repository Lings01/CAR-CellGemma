"""Reapply the published, fixed Fig. 4 panel to new baseline profiles.
No fitting, changing of interventions, donor weighting by outcome or optimisation.
"""
from pathlib import Path
import importlib.util,sys,os,hashlib,json,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
P=ROOT.parents[1]; sys.path.insert(0,str(ROOT.parent/'paired'))
from infer_future import wait_for_idle
from paired_data import M
def choose():
 x=pd.read_csv(M/'baseline_branch_samples_v3.csv')
 r=x.loc[x.timepoint.eq('infusion')&x.blind_external_loco&x.car_target.eq('CD19')&x.modality.eq('CAR_T')&x.n_t_cells.ge(100)&x.bag_id.notna()&x.compartment_type.eq('IP')].copy()
 ref=r.loc[r.cohort_id=='GSE197268','loco_group'].unique();assert len(ref)==1
 r=r[~r.loco_group.isin(ref)]
 out=[]
 for key,g in r.groupby('loco_group'):
  # Retain a single accession per study group to avoid overlapping collections.
  best=g.cohort_id.value_counts().index[0]
  z=g[g.cohort_id==best].copy()
  z['order']=[hashlib.sha256(('20261214|'+i).encode()).hexdigest() for i in z.bag_id]
  for j,bid in enumerate(z.sort_values('order').head(3).bag_id.tolist()):
   out.append([best,len(z),f'{best}-{j+1}',bid])
 assert len(out)==12 and len(set(v[3] for v in out))==12
 print('Products',[(k,n) for k,n,_,_ in out[::3]])
 return out
def run():
 prod=choose()
 if '--audit' in sys.argv:return
 wait_for_idle()
 spec=importlib.util.spec_from_file_location('screen',P/'scripts/02_run_v31_gene_cases_and_insilico_screen_gpu.py')
 mod=importlib.util.module_from_spec(spec);sys.modules['screen']=mod;spec.loader.exec_module(mod)
 genes,idx,_,_=mod.load_gene_vocab(mod.VOCAB_PATH)
 assert genes==[g.upper() for g in json.loads((mod.V31/'data/processed/gene_vocab.json').read_text())['genes']]
 fig=pd.read_csv(P/'data_v31/fig4_insilico_screen_v31.csv')
 assert len(fig)==36 and fig.target.nunique()==36 and fig.baseline_eid.nunique()==1
 kg=json.loads(mod.KG_PATH.read_text())
 md=json.loads((mod.V31/'corpus/mean_delta_global/car_perturb_t.json').read_text())
 md=md.get('mean_delta',md)
 prior=np.array([md.get(g,0) for g in genes],dtype=np.float32)
 indices={k:[idx[s] for s in v if s in idx] for k,v in mod.EXTENDED_PROGRAMS.items()}
 device,tkn,model,bb,head,ctx,max_len=mod.load_v31_model_gpu()
 assert str(device).startswith('cuda')
 def apply(x,sel):
  base=np.maximum(x+prior,0).astype(np.float32)
  src=mod.top_k_gene_sentence(x,genes,1000);mean=mod.top_k_gene_sentence(base,genes,1000)
  rows=[]
  for j,q in sel.iterrows():
   target=q.target
   if q['mode'] in ['LOF','GOF']:
    header=('Gene knockdown: ' if q['mode']=='LOF' else 'Gene activation: ')+kg.get(target,f'{target} gene')
   else:
    assert q['mode']=='CONSTRUCT'
    co='4-1BBz' if '41BB' in target or '4-1BB' in target else 'CD28z'
    header=f'Treatment: CAR construct (CD19-targeted CAR_T; construct: {target}; domain: {co}; compartment: CAR_T; costim_domain: {co}; compartment_type: in_vitro)'
   prompt=f'{mod.PREAMBLE}\n\n{header}\n\nSource: {src}\n\nMean Global prediction: {mean}\nTarget: '
   a,_=mod.predict_single_v31(device,tkn,model,bb,head,prompt,x,base,max_len)
   rows.append({'panel_index':j+1,'class':q.bio_class,**{k:float(np.mean(a[ix])) for k,ix in indices.items()}})
  return pd.DataFrame(rows)
 vs=mod.SplitVectorStore(mod.V31/'corpus/vectors',splits=['test_loco_clinical'])
 orig=vs.get(fig.baseline_eid.iloc[0])[0]
 sample=fig.iloc[[0,18,24,32]]
 audit=apply(orig,sample)
 err=np.max(abs(audit[list(indices)].to_numpy()-sample[['prog_raw_'+k for k in indices]].to_numpy()))
 print('Original programme score check, maximum absolute discrepancy:',err,flush=True)
 assert err<1e-5
 provenance=dict(checkpoint=str(mod.CKPT_DIR),max_tokens=max_len,reference_max_difference=err,baseline='patient-level T-cell expression in independent infusion products',input_table_sha256=hashlib.sha256((P/'data_v31/fig4_insilico_screen_v31.csv').read_bytes()).hexdigest())
 (ROOT/'products_check.json').write_text(json.dumps(provenance,indent=2))
 t0=time.monotonic()
 for k,(cohort,n,ident,bid) in enumerate(prod):
  dst=ROOT/f'profile_{k+1:02d}.csv'
  if dst.exists():
   exist=pd.read_csv(dst)
   assert len(exist)==36 and exist['product'].eq(ident).all()
   continue
  with np.load(M/'bags'/f'{bid}.npz') as z:x=z['baseline_t_expr']
  dat=apply(x,fig);dat.insert(0,'product',ident);dat.insert(0,'cohort',cohort);dat.insert(0,'n_candidates',n)
  dat.to_csv(dst.with_suffix('.tmp'),index=False)
  os.replace(dst.with_suffix('.tmp'),dst)
  print('Completed',k+1,'of',len(prod),'elapsed',round(time.monotonic()-t0,1),flush=True)
 print('Finished frozen evaluation',flush=True)
if __name__=='__main__':run()
