def compute(stats, families_by_id, all_only=False):
    import numpy as np
    from collections import defaultdict
    def summarize(items):
        families=defaultdict(list)
        for i, metrics in items:
            families[families_by_id[i]].append(metrics)
        x=np.stack([np.mean(v,axis=0) for v in families.values()])
        rng=np.random.default_rng(20261120)
        sims=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
        lo,hi=np.percentile(sims,[2.5,97.5],axis=0)
        means=x.mean(0)
        leave=(means*len(x)-x)/(len(x)-1)
        return dict(n_items=len(items),n_clusters=len(x),mean=means.tolist(),low=lo.tolist(),high=hi.tolist(),positive=(x>0).sum(0).tolist(),leave_lo=leave.min(0).tolist(),leave_hi=leave.max(0).tolist())
    if all_only:
        return summarize(stats.items())
    return {name:summarize([(i,v) for i,v in stats.items() if keep(i)]) for name,keep in [
        ('all',lambda i:True),('country_removed',lambda i:not i.endswith('-entity')),('country_retained',lambda i:i.endswith('-entity')),('capitals',lambda i:'-capital' in i),('languages',lambda i:'-language' in i)] if any(keep(i) for i in stats)}

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

def read_jsonl(path):
    return [json.loads(line) for line in path.open()]

def summarize(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    items=read_jsonl(directory/'items.jsonl')
    rows=read_jsonl(directory/'results.jsonl')
    sanity=read_jsonl(directory/'sanity.jsonl')
    layers=manifest['layers_patched']
    assert all(r.get('pass') for r in sanity)
    assert len(set(r['id'] for r in items))==len(items)
    eligible=[r for r in items if r['eligible']]
    assert not any(r.get('error') for r in items)
    raw={(r['id'],r['truth_mode'],r['site'],r['layer'],r['prompt_condition']):r for r in rows}
    assert len(raw)==len(rows)==len(eligible)*(4+4*len(layers))
    assert all(abs(r['logp_A_minus_logp_B']-(r['logit_A']-r['logit_B']))<2e-5 for r in rows)
    stats={}
    baselines={}
    rates=Counter()
    columns=['baseline_gap_B','D_B','R_B','E_B','D_A','R_A','E_A','I','target_change_logp_A_B','target_change_logp_B_B']
    def get_odds(r):
        return r['logp_A_minus_logp_B']
    for item in eligible:
        key=item['id']
        per_fact={}
        for tm,letter in [('conflict','B'),('aligned','A')]:
            def row(site='none',layer=-1,cond='strong'):
                return raw[key,tm,site,layer,cond]
            base=row()
            weak=row(cond='weak')
            for tag,b in [('strong',base),('weak',weak)]:
                rates[tm+'_'+tag+'_correct']+=b['greedy_is_'+letter]
                rates[tm+'_'+tag+'_pair_correct']+=(get_odds(b)>0 if letter=='A' else get_odds(b)<0)
                rates[tm+'_'+tag+'_greedy_A']+=b['greedy_is_A']
                for c in ['A','B']: rates[tm+'_'+tag+'_sum_prob_'+c]+=b['p_'+c]
            eff=[]
            for l in layers:
                target,rand=row('last',l),row('rand',l)
                assert target['same_token_at_site'] and rand['same_token_at_site']
                assert target['same_abs_pos'] and rand['same_abs_pos'] and not rand['rand_identical_past']
                for site,b in [('last',target),('rand',rand)]:
                    ok=b['greedy_is_'+letter]
                    prefix=tm+'_'+site
                    rates[prefix+'_correct']+=ok
                    rates[prefix+'_pair_correct']+=(get_odds(b)>0 if letter=='A' else get_odds(b)<0)
                    rates[prefix+'_wrong_to_right']+=ok and not base['greedy_is_'+letter]
                    rates[prefix+'_right_to_wrong']+=not ok and base['greedy_is_'+letter]
                    rates[prefix+'_greedy_A']+=b['greedy_is_A']
                eff.append([get_odds(base)-get_odds(weak),get_odds(base)-get_odds(target),
                            get_odds(base)-get_odds(rand),get_odds(rand)-get_odds(target),
                            target['logp_A']-base['logp_A'],target['logp_B']-base['logp_B']])
            per_fact[letter]=np.array(eff)
        a,b=per_fact['A'],per_fact['B']
        stats[key]=np.column_stack((b[:,:4],a[:,1:4],b[:,3]-a[:,3],b[:,4:6]))
        baselines[key]={tm:{cond:raw[key,tm,'none',-1,cond]['greedy_token'] for cond in ['strong','weak']} for tm in ['conflict','aligned']}
    # Compute one layer-mean vector per item before resampling entire countries.
    families={r["id"]:r["family"] for r in eligible}
    groups=compute({i:np.mean(v,axis=0) for i,v in stats.items()},families)
    for name,ids in [
        ('strong_top1',[r['id'] for r in eligible if r['strong_rankA']==1]),
        ('strong_over_half',[r['id'] for r in eligible if r['strong_pA']>=.5]),
        ('weak_B_under_tenth',[r['id'] for r in eligible if r['prefix_weak_p_B']<.1])]:
        if len({families[i] for i in ids})>1:
            groups[name]=compute({i:stats[i].mean(0) for i in ids},families,all_only=True)
    layer_groups={}
    for j,l in enumerate(layers):
        layer_groups[l]=compute({i:v[j] for i,v in stats.items()},families,all_only=True)
    return dict(columns=columns,groups=groups,layers=layer_groups,counts=dict(rates),total=len(items),
                eligible=len(eligible),rows=len(rows),rejected={r['id']:r['reject_reasons'] for r in items if not r['eligible']},
                sanity=len(sanity),baseline_greedy=baselines)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    (args.results/'summary.json').write_text(json.dumps(summarize(args.results),ensure_ascii=False,indent=2)+'\n')
