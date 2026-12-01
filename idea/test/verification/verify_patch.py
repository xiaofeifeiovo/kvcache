"""Independently recompute one prompt's target-position patches in FP32."""
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

base = 'tmp/weights'
t = AutoTokenizer.from_pretrained(base)
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
r = json.loads(Path('stimuli.jsonl').read_text().splitlines()[0])
def ids(s):
    return t(s,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
aid,bid = [ids(' '+r[k]).item() for k in ['A','B']]
layers=m.model.layers
n=len(layers)
def forward(x):
    return m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
@torch.inference_mode()
def trial(fact):
    # Capture normalized inputs, allowing K and V to be recomputed by the original projections.
    mem={}
    handles=[]
    for j,layer in enumerate(layers):
        def capture(_,args,j=j):
            mem[j]=args[0][0,-1].clone()
        handles.append(layer.self_attn.k_proj.register_forward_pre_hook(capture))
    forward(ids(r['weak']))
    for h in handles:h.remove()
    x=ids(r['strong']+r['suffix'].format(truth=r[fact]))
    pos=ids(r['strong']).shape[1]-1
    ctrl=forward(x)[0]
    results=[]
    for start in range(0,n,4):
        width=min(4,n-start)
        handles=[]
        for index in range(start,start+width):
            def replace(_,args,index=index):
                v=args[0].clone()
                v[index-start,pos]=mem[index]
                return (v,)
            for proj in (layers[index].self_attn.k_proj,layers[index].self_attn.v_proj):
                handles.append(proj.register_forward_pre_hook(replace))
        z=forward(x.expand(width,-1))
        for h in handles:h.remove()
        results.extend((z[:,aid]-z[:,bid]).tolist())
    return dict(baseline=(ctrl[aid]-ctrl[bid]).item(),target=results)
Path('tmp/fp32_patch.json').write_text(json.dumps({f:trial(f) for f in ['A','B']}))
