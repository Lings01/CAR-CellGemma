"""Frozen, inference-only test of interaction text. Does not change source code or any checkpoint.
Run via run.sh on the original server. All new files stay under this script's directory.
"""
from pathlib import Path
import os, sys, csv, re, json, time, hashlib, random, importlib, collections, subprocess
from functools import lru_cache
OUT = Path(__file__).resolve().parent
if OUT.name != 'language' or OUT.parent.name!='NBT_validation_20261214': raise ValueError(OUT)
ROOT=OUT.parents[1]
V=Path('./workspace/v3_1')
S=V/'scripts/training_v3_1'
C=V/'checkpoints/p1a_dense_pure_v3_1/best_val_composite'
MODEL=Path('./models/cellgemma-e4b')
DIAG=V/'eval/v3_1_benchmark/benchmark_per_example_diagnostics.csv'
ART=ROOT/'data_v31/external_perturbation_per_example.csv'
SFT=V/'corpus/sft/test_unseen_perturbations.jsonl'
VOC=V/'data/processed/gene_vocab.json'
AX='Axis1_UnseenPerturbations'
REF='V3_1_Dense_PureNeural'
NOL='Matched_Dense_ResNet_NoLLM'
SEEDS=(20261214,20261215,20261216)
METRICS=['deg512_bio_spearman','genome_lfc_bio_spearman','top20_bio_dir','top50_bio_spearman','delta_rmse']
sys.path.insert(0,str(S))
B=importlib.import_module('05_eval_car_cellgemma_v3_1_benchmark')
import numpy as np, pandas as pd, torch
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        return h.hexdigest()
def gpu_check():
    used,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits','-i','0'],text=True).strip().split(','))
    print('GPU0 memory MiB and utilization before loading:',used,util,flush=True)
    if used>1200 or util>20: raise RuntimeError('GPU already busy; reschedule.')
def main():
    B.set_seed(42)
    art=pd.read_csv(ART)
    art=art[art.axis==AX]
    ref=art[art.arm==REF].set_index('example_id',verify_integrity=True)
    nol=art[art.arm==NOL].set_index('example_id',verify_integrity=True).loc[ref.index]
    assert len(ref)==len(nol)==96 and ref.cohort_id.nunique()==31
    diag=pd.read_csv(DIAG)
    diag=diag[(diag.axis==AX)&(diag.arm==REF)].set_index('example_id',verify_integrity=True)
    assert set(diag.index)==set(ref.index)
    assert np.allclose(diag.loc[ref.index,METRICS],ref[METRICS],atol=0,rtol=0)
    with SFT.open() as f:
        records={d['example_id']:d for d in map(json.loads,f) if d['example_id'] in ref.index}
    assert len(records)==96
    rows=[records[e] for e in ref.index]
    cfg=json.loads((C/'dense_config.json').read_text())
    assert cfg['use_v3_context'] and cfg['arch_mode']=='pure_neural'
    max_len=int(cfg['max_prompt_tokens'])
    tokenizer=B.AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='right'
    @lru_cache(None)
    def enc(s):return tokenizer.encode(s,add_special_tokens=False)
    def length_signature(s):
        return (len(enc('\n'+s+' functional X')),len(enc('\nX functional '+s)))
    def prepare(r):
        p,_=B.extract_prompt_and_target(r,use_v3_context=True)
        lines=[line for line in p.splitlines() if ' functional ' in line]
        assert all(re.fullmatch(r'\S+ functional \S+',x) for x in lines)
        if lines:
            target=re.search(r'Gene (?:activation|knockdown): (\S+)',p).group(1)
            assert target==lines[0].split()[0] and ('\n'+'\n'.join(lines)) in p
        else: target=''
        return p,lines,target
    data=[prepare(r) for r in rows]
    symbols=sorted({x for p,lines,t in data for ln in lines for x in ln.split(' functional ')})
    bywidth=collections.defaultdict(list)
    for s in symbols: bywidth[length_signature(s)].append(s)
    print('Prompts with interaction statements:',sum(bool(x[1]) for x in data),'token length groups:',{k:len(v) for k,v in bywidth.items()},flush=True)
    @lru_cache(None)
    def permute(target,seed):
        # The named perturbation stays in place. Derange all other node labels within
        # token-width groups, with a consistent mapping across all repeats of a target.
        rng=random.Random(str(seed)+'|'+target)
        mapping={target:target}
        for syms in bywidth.values():
            pool=[s for s in syms if s!=target]
            rng.shuffle(pool)
            if pool:
                shift=rng.randrange(1,len(pool)) if len(pool)>1 else 0
                mapping.update(dict(zip(pool,pool[shift:]+pool[:shift])))
        assert len(set(mapping.values()))==len(mapping)
        return mapping
    def locate(all_ids,block):
        for j,t in enumerate(all_ids):
            if t==block[0] and all_ids[j:j+len(block)]==block:return j
        raise ValueError('A functional block was not wholly observed under the native token cap')
    prompts={};audit=[]
    for r,(p,lines,target) in zip(rows,data):
        e=r['example_id']
        ids=B.encode_prompt_ids(tokenizer,p,max_prompt_tokens=max_len)
        assert len(ids)<=max_len
        prompts['full',e]=ids
        info=dict(example_id=e,cohort_id=r['cohort_id'],perturbation=r['perturbation_name'],modality=r['perturbation_type'],bucket=r['task_bucket_v3'],globally_unseen=bool(r['novel_perturbation_globally']),n_edges=len(lines),editable=bool(lines),contains_generic_text='is a human protein-coding gene.' in p,full_tokens=len(ids),full_ids_sha256=digest(ids))
        if lines:
            block=enc('\n'+'\n'.join(lines))
            j=locate(ids,block);end=j+len(block)
            left,right=ids[:j],ids[end:]
            prompts['identity',e]=left+right
            info.update(identity_tokens=len(left)+len(right),fixed_prefix=len(left),fixed_suffix=len(right),identity_ids_sha256=digest(left+right))
            for k,seed in enumerate(SEEDS,1):
                mapping=permute(target,seed)
                new=[' functional '.join(mapping[s] for s in ln.split(' functional ')) for ln in lines]
                edited=enc('\n'+'\n'.join(new))
                if len(edited)!=len(block): raise RuntimeError((target,len(edited),len(block)))
                assert edited!=block
                prompts[f'shuffle{k}',e]=left+edited+right
                info[f'shuffle{k}_ids_sha256']=digest(left+edited+right)
                info[f'shuffle{k}_edges_changed']=sum(x!=y for x,y in zip(new,lines))
            assert len({tuple(prompts[f'shuffle{k}',e]) for k in range(1,4)})==3
        audit.append(info)
    ad=pd.DataFrame(audit)
    ad.to_csv(OUT/'prompt_audit.csv',index=False)
    assert ad.editable.sum()==54 and ad.loc[ad.editable,'cohort_id'].nunique()==15
    print('Input audit passed',ad.groupby(['modality','editable']).size(),flush=True)
    # Run canonical evaluator in memory; only the already-tokenized input changes.
    # No re-tokenization of shortened prompts, so no extra gene tokens can enter.
    arms=['full','identity','shuffle1','shuffle2','shuffle3']
    key_to_ae={str(i):(arm,r['example_id']) for i,(arm,r) in enumerate((a,r) for a in arms for r in rows if (a,r['example_id']) in prompts)}
    jobs=[dict(records[e],prompt_v3_context='cached_input_'+k) for k,(a,e) in key_to_ae.items()]
    jobspec=[(a,e) for a,e in key_to_ae.values()]
    def get_ids(tokenizer,prompt,max_prompt_tokens):
        assert max_prompt_tokens==max_len and prompt.startswith('cached_input_')
        return prompts[key_to_ae[prompt[13:]]]
    genes,g2i,_,clean=B.load_gene_vocab(VOC)
    vs=B.SplitVectorStore(V/'corpus/vectors',splits=['test_unseen_perturbations'])
    assert all(e in vs for e in ref.index)
    B.encode_prompt_ids=get_ids
    captured=[];original_score=B.score_prediction
    t0=time.time()
    def score(*args,**kwargs):
        d,h=original_score(*args,**kwargs)
        i=len(captured);arm,e=jobspec[i];assert d['example_id']==e
        captured.append(dict(variant=arm,example_id=e,**{m:d[m] for m in METRICS}))
        if len(captured)%12==0 or len(captured)==len(jobs):
            print(f'{len(captured)}/{len(jobs)} {arm} {time.time()-t0:.0f}s',flush=True)
            pd.DataFrame(captured).to_csv(OUT/'inference_progress.csv',index=False)
        if len(captured)==96:
            chk=pd.DataFrame(captured).set_index('example_id')
            delta=(chk[METRICS]-ref[METRICS]).abs()
            print('Maximum absolute reference discrepancies',delta.max().to_dict(),flush=True)
            delta.to_csv(OUT/'reference_discrepancies.csv')
            if delta.to_numpy().max()>0.0001:raise RuntimeError('Failed reference reproduction')
        return d,h
    B.score_prediction=score
    if '--audit-only' in sys.argv:return
    gpu_check()
    with torch.no_grad():
        B.evaluate_dense_checkpoint(REF,C,str(MODEL),'sdpa',{AX:jobs},vs,genes,g2i,clean,max_len,torch.device('cuda:0'))
    assert len(captured)==len(jobs)
    final=[]
    lookup={(r['variant'],r['example_id']):r for r in captured}
    for arm in arms+['no_language']:
        for e in ref.index:
            if arm=='no_language':scores=nol.loc[e];kind='archived_model'
            elif (arm,e) in lookup:scores=lookup[arm,e];kind='rerun'
            else:
                assert (not records[e]['prompt_v3_context'].count(' functional ')) and arm!='full'
                scores=lookup['full',e];kind='unchanged_input'
            final.append(dict(example_id=e,variant=arm,status=kind,**{m:scores[m] for m in METRICS}))
    pd.DataFrame(final).to_csv(OUT/'transition_scores.csv',index=False)
    meta={'shuffle_seeds':SEEDS,'axis':AX,'n_forward_passes':len(jobs),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'max_tokens':max_len,'runtime_s':time.time()-t0,'peak_memory_GiB':torch.cuda.max_memory_allocated()/2**30,'sha256':{str(p):sha(p) for p in (Path(__file__),ART,DIAG,SFT,VOC,Path(B.__file__),S/'car_cellgemma_utils_v3_1.py',C/'dense_config.json',C/'dense_head.safetensors',C/'lora_adapter/adapter_model.safetensors') if p.is_file()}}
    (OUT/'run_manifest.json').write_text(json.dumps(meta,indent=2))
    print('COMPLETED',meta['runtime_s'],flush=True)
if __name__=='__main__':main()
