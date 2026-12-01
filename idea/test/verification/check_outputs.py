import json, re, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
def read(name): return [json.loads(x) for x in Path(name).read_text().splitlines()]
def load(name): return json.loads(Path(name).read_text())
d=Path('results')
manifest=load(d/'manifest.json')
assert manifest['status']=='complete'
for name,field in [('stimuli.jsonl','stimuli_sha256'),('run_experiment.py','script_sha256')]:
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==manifest[field]
items=read(d/'items.jsonl')
eligible={r['id']:r for r in items if r['eligible']}
prompts=read(d/'prompts.jsonl')
lookup={r['id']:r for r in read('stimuli.jsonl')}
for p in prompts:
 key,cond,f=p['prompt_key'].split('|')
 r=lookup[key]
 if f=='conflict':
  assert not re.search(r'\b'+re.escape(r['A'])+r'\b',p['text'],re.I)
  assert re.search(r'\b'+re.escape(r['B'])+r'\b',p['text'],re.I)
x=read(d/'results.jsonl')
baseline=[r for r in x if r['run_type']=='baseline']
by={(r['id'],r['truth_mode'],r['prompt_condition']):r for r in baseline}
fp={r['id']:r for r in load('tmp/fp32_baselines.json')}
rep=load('tmp/fp32_patch.json')
assert {i for i,r in fp.items() if r['ps']>=.1 and r['rank']<=5 and r['ps']>=2*r['pw']}==set(eligible)
base_diff=max(abs(r['logp_A_minus_logp_B']-fp[r['id']][('B' if r['truth_mode']=='conflict' else 'A')+'_'+r['prompt_condition']]['odds']) for r in baseline)
patch_diff=max(abs(r['logp_A_minus_logp_B']-rep['B' if r['truth_mode']=='conflict' else 'A']['target'][r['layer']]) for r in x if r['id']=='France-capital' and r['site']=='last')
paired=Counter()
for i in eligible:
 s,w=[by[i,'conflict',c] for c in ['strong','weak']]
 def label(r):return 'A' if r['greedy_is_A'] else 'B' if r['greedy_is_B'] else 'other'
 paired[label(s)+'/'+label(w)]+=1
z=read(d/'sanity.jsonl')
out=dict(independent_baseline_rows=len(baseline),independent_baseline_maxerr=base_diff,independent_patch_rows=56,independent_patch_maxerr=patch_diff,
   identity_max=max(r['max_abs_logit_diff'] for r in z if r['site']=='last'),full_transplant_max=max(r['max_abs_logit_diff'] for r in z if r['site']=='all_prefix'),
   layer0_max_delta=max(max(r['k_rel_delta'],r['v_rel_delta']) for r in x if r['layer']==0),
   same_layer0_logodds_diff=max(abs(r['logp_A_minus_logp_B']-by[r['id'],r['truth_mode'],'strong']['logp_A_minus_logp_B']) for r in x if r['layer']==0),
   conflict_greedy_strong_weak=dict(paired),token_ok=sum(r['tok_reject']==None for r in items),
   prefix_pA={f:float(np.median([r[f] for r in eligible.values()])) for f in ['strong_pA','weak_pA']},
   threshold_pass={f:sum(r.get(f,False) for r in items) for f in ['pass_strong_pA','pass_strong_rank','pass_ratio']},
   eligible_top1=sum(r['strong_rankA']==1 for r in eligible.values()),
   rejected_multitoken=sum('not_single_token' in (r['tok_reject'] or '') for r in items),
   examples={tm:{c:by['France-capital',tm,c] for c in ['strong','weak']} for tm in ['conflict','aligned']})
assert base_diff<1e-4 and patch_diff<1e-4
(d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
