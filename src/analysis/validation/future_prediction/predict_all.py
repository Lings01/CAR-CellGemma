"""Replay the clinical forward pass. Preserve the unsummarised residuals for evaluation on the original server."""
import importlib.util,sys,os,json,tempfile
from pathlib import Path
import numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'paired'))
from paired_data import V,M,CK,SRC,cols,allmods,read_data
from infer_future import wait_for_idle
def run():
 if (OUT/'predicted.npz').exists():return
 wait_for_idle()
 df=read_data().query('external').sort_values(['window','cohort_id','patient_id']).reset_index(drop=True)
 assert len(df)==108 and df.time_match.all()
 sp=importlib.util.spec_from_file_location('clinic',SRC)
 mod=importlib.util.module_from_spec(sp);sys.modules['clinic']=mod;sp.loader.exec_module(mod)
 mod.set_seed(42)
 genes,g2i,*_=mod.load_gene_vocab(V/'data/processed/gene_vocab.json')
 prov=json.loads(str(np.load(CK,allow_pickle=False)['provenance_json'][0]))
 data={a['bag_id']:a for a in map(json.loads,open(M/'baseline_bags_index_v3.jsonl'))}
 save=[]
 original=mod._summarize_virtual_delta
 def record(delta,*args):
  assert delta is not None and len(delta)==20273
  save.append(np.array(delta).copy())
  return original(delta,*args)
 mod._summarize_virtual_delta=record
 keep=['baseline_t_expr','baseline_tumor_expr','measured_mask','clean_bio_mask','t_dominant_cell_type','tumor_dominant_cell_type','t_prompt_for_counterfactual']
 with tempfile.TemporaryDirectory(dir=OUT) as temp:
  temp=Path(temp);(temp/'bags').mkdir()
  rec=[]
  for i,row in df.iterrows():
   stub=f'external_{i}'
   with np.load(M/'bags'/(row.primary_bag_id+'.npz')) as f:
    a={k:f[k] for k in keep}
   text=a['t_prompt_for_counterfactual'].item()
   assert text.count(' to early_post;')==1
   a['t_prompt_for_counterfactual']=np.array(text.replace(' to early_post;',f' to {row.window};'))
   a['tumor_prompt_for_counterfactual']=np.array('')
   np.savez(temp/'bags'/(stub+'.npz'),**a)
   rec.append(dict(data[row.primary_bag_id],bag_id=stub,npz_path=''))
  res,fn,runinfo=mod.extract_or_load_stream2_virtual_deltas(rec,temp,V/'corpus',prov['model_path'],Path(prov['dense_ckpt_dir']),genes,g2i,temp/'new.npz',max_prompt_tokens=2304)
  c=cols('vdelta_t_hm_',allmods)
  agg=pd.DataFrame.from_dict(res,orient='index',columns=fn).loc[[r['bag_id'] for r in rec],c].values
  error=float(np.max(abs(agg-df[c].values)))
  print('Max absolute difference for 15 programmes over 108 pairs',error)
  assert error < 1e-5 and np.isfinite(save).all() and len(save)==108
  np.savez_compressed(OUT/'predicted.tmp.npz',bags=df.primary_bag_id.to_numpy(dtype=str),windows=df.window.to_numpy(dtype=str),change=np.array(save))
  os.replace(OUT/'predicted.tmp.npz',OUT/'predicted.npz')
  (OUT/'validation.json').write_text(json.dumps(dict(**runinfo,programme_max_absolute_error=error,genes=len(genes)),indent=2))
if __name__=='__main__':run()
