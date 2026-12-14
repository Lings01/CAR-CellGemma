"""Apply the frozen clinical head at the d28 horizon, checking early-window parity first.
All temporary inputs and the new forecast cache live in this analysis directory.
"""
import os,sys,json,importlib.util,tempfile,time,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from paired_data import ROOT,V,T,CK,SRC,M,cols,allmods,read_data
def wait_for_idle():
 for trial in range(180):
  lines=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  fr,load=map(int,lines.splitlines()[0].split(','))
  if fr>45500 and load<10:return
  if trial%6==0:print('Waiting for idle device',fr,load,flush=True)
  time.sleep(10)
 raise TimeoutError('GPU busy')
def infer():
 if (ROOT/'time_matched.npz').exists():print('Using completed time-matched cache.');return
 wait_for_idle()
 spec=importlib.util.spec_from_file_location("clinical",SRC)
 module=importlib.util.module_from_spec(spec)
 sys.modules[spec.name]=module
 spec.loader.exec_module(module)
 module.set_seed(42)
 bag={p['bag_id']:p for p in map(json.loads,open(M/'baseline_bags_index_v3.jsonl'))}
 genes,g2i,*_=module.load_gene_vocab(V/'data/processed/gene_vocab.json')
 cache=np.load(CK,allow_pickle=False); prov=json.loads(str(cache['provenance_json'][0]))
 old=pd.DataFrame(cache['features'],index=cache['bag_ids'],columns=cache['feature_names'])
 l=read_data()
 ids=l[l.window=='d28'].primary_bag_id.tolist()
 early=l[(l.window=='early_post') & l.external].groupby('cohort_id').first().primary_bag_id.tolist()
 assert len(ids)==len(set(ids))==127 and len(early)==8
 names=cols('vdelta_t_hm_',allmods)
 with tempfile.TemporaryDirectory(dir=ROOT) as td:
  temp=Path(td);(temp/'bags').mkdir()
  rec=[]
  for j,bid in enumerate(early+ids):
   stub='sample'+str(j)
   with np.load(M/'bags'/f'{bid}.npz',allow_pickle=False) as z:
    inp={k:z[k] for k in ['baseline_t_expr','baseline_tumor_expr','measured_mask','clean_bio_mask','t_dominant_cell_type','tumor_dominant_cell_type','t_prompt_for_counterfactual']}
    text=inp['t_prompt_for_counterfactual'].item()
    assert text.count(' to early_post;')==1
    if j>=len(early):
     inp['t_prompt_for_counterfactual']=np.array(text.replace(' to early_post;',' to d28;'))
    inp['tumor_prompt_for_counterfactual']=np.array('')
    np.savez(temp/'bags'/f'{stub}.npz',**inp)
    rec.append(dict(bag[bid],bag_id=stub,npz_path=''))
  mat,fields,run=module.extract_or_load_stream2_virtual_deltas(rec,temp,V/'corpus',prov['model_path'],Path(prov['dense_ckpt_dir']),genes,g2i,temp/'forecast.npz',max_prompt_tokens=2304)
  arr=pd.DataFrame.from_dict(mat,orient='index',columns=fields).loc[[x['bag_id'] for x in rec],names].to_numpy()
  err=abs(arr[:len(early)]-old.loc[early,names].values)
  print('Reproduction check',np.max(err),np.median(err),flush=True)
  run.update({'early_replication_checks':len(early),'max_early_error':float(np.max(err)),'n_d28':len(ids),'target_header':'d28','early_header':'early_post','max_prompt_tokens':2304})
  (ROOT/'horizon_check.json').write_text(json.dumps(run,indent=2))
  assert np.isfinite(arr).all() and np.max(err)<1e-5
  np.savez_compressed(ROOT/'time_matched.tmp.npz',bags=np.array(ids,dtype=str),delta=arr[len(early):],features=np.asarray(names,dtype=str))
  os.replace(ROOT/'time_matched.tmp.npz',ROOT/'time_matched.npz')
 print('Finished time-matched evaluation',flush=True)
if __name__=='__main__': infer()
