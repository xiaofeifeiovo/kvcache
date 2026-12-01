"""Follow-up: patch the same position in all layers in a single forward pass."""
import json
from pathlib import Path
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from run_experiment import Runner, KVHooks, find_kv_modules, measure_rows
from analyze_results import compute
import numpy as np

def run(model_path, directory):
    model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval()
    tok=AutoTokenizer.from_pretrained(model_path)
    hooks=KVHooks(find_kv_modules(model))
    runner=Runner(model,hooks,'cuda')
    def read(name): return [json.loads(l) for l in (directory/name).open()]
    prompts={r['prompt_key']:torch.tensor([r['input_ids']]) for r in read('prompts.jsonl')}
    items=[r for r in read('items.jsonl') if r['eligible']]
    baseline={(r['id'],r['truth_mode']):r for r in read('results.jsonl') if r['run_type']=='baseline' and r['prompt_condition']=='strong'}
    pairs={}
    counts={}
    n=model.config.num_hidden_layers
    with (directory/'joint.jsonl').open('w') as out:
        for r in items:
            name=r['id']
            family=r['family']
            by_fact={}
            for mode,correct in [('conflict','B'),('aligned','A')]:
                strong,weak=[prompts[f'{name}|{p}|{mode}'] for p in ['strong','weak']]
                runner.last_logits(weak,mode='capture')
                donor=hooks.cache
                odds={}
                for site,pos in [('last',r['strong_prefix_len']-1),('rand',r['rand_pos'])]:
                    plan={j:[(0,pos,{k:donor[j,k][pos] for k in ['k','v']})] for j in range(n)}
                    z=runner.last_logits(strong,mode='patch',plan=plan)
                    assert len(hooks.applied)==2*n and all(c==1 for c in hooks.applied.values())
                    m=measure_rows(z,r['A_id'],r['B_id'],tok)[0]
                    out.write(json.dumps(dict(id=name,family=family,truth_mode=mode,site=site,position=pos,**m))+'\n')
                    key=mode+'_'+site
                    counts[key]=counts.get(key,0)+int(m['greedy_is_'+correct])
                    odds[site]=m['logp_A_minus_logp_B']
                base=baseline[name,mode]['logp_A_minus_logp_B']
                by_fact[mode]=[base-odds['last'],base-odds['rand'],odds['rand']-odds['last']]
            b,a=by_fact['conflict'],by_fact['aligned']
            pairs[name]=np.array(b+a+[b[2]-a[2]])
    hooks.remove()
    summary=dict(columns=['D_B','R_B','E_B','D_A','R_A','E_A','I'],correct_counts=counts,groups=compute(pairs,{r['id']:r['family'] for r in items}))
    (directory/'joint_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    run(args.model,args.results)
