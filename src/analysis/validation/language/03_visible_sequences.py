"""Document which generated sections are still visible to the frozen checkpoint at the token limit."""
from pathlib import Path
import os, sys, json, re
from collections import Counter
OUT=Path(__file__).resolve().parent
V=Path('./workspace/v3_1')
sys.path.insert(0,str(V/'scripts/training_v3_1'))
from car_cellgemma_utils_v3_1 import encode_prompt_ids, extract_prompt_and_target, GEMMA4_MODEL_BRIDGE
from transformers import AutoTokenizer
import pandas as pd
tok=AutoTokenizer.from_pretrained('./models/cellgemma-e4b',local_files_only=True)
art=pd.read_csv(OUT.parents[1]/'data_v31/external_perturbation_per_example.csv')
art=art[art.arm=='V3_1_Dense_PureNeural'].set_index('example_id',verify_integrity=True)
assert len(art)==288
rows=[]
for split in ['test_unseen_perturbations','test_internal','test_loco_clinical']:
    with (V/'corpus/sft'/f'{split}.jsonl').open() as file:
        for rec in map(json.loads,file):
            e=rec['example_id']
            if e not in art.index:continue
            p,_=extract_prompt_and_target(rec,use_v3_context=True)
            ids=encode_prompt_ids(tok,p,max_prompt_tokens=2560)
            decoded=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False).split(GEMMA4_MODEL_BRIDGE)[0]
            flags=dict(example_id=e,axis=art.at[e,'axis'],n_tokens=len(ids),has_graph=' functional ' in p)
            for label,h in [('source','Source: '),('mean','Mean Global prediction: ')]:
                def count(x):
                    s=x.split('\n'+h,1)
                    return len(s[1].split('\n',1)[0].split()) if len(s)==2 else 0
                flags[label+'_prepared']=count(p)
                flags[label+'_seen_approx']=count(decoded)
                flags[label+'_header_seen']=('\n'+h.strip()) in decoded
            flags['target_header_seen']='\nTarget:' in decoded
            rows.append(flags)
df=pd.DataFrame(rows)
assert len(df)==288
df.to_csv(OUT/'visible_sequences.csv',index=False)
print(df.groupby('axis')[['has_graph','source_header_seen','mean_header_seen','target_header_seen']].sum().to_string())
print(df.groupby(['axis','has_graph'])[['n_tokens','source_prepared','source_seen_approx','mean_prepared','mean_seen_approx']].median().to_string())
