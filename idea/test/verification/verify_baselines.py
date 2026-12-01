import json, torch, hashlib
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
base=Path('tmp/weights')
md=hashlib.file_digest(open(base/'model.safetensors','rb'),'sha256').hexdigest()
assert md=='a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796'
print('Verified SHA256',md,flush=True)
t=AutoTokenizer.from_pretrained(base)
m=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval()
@torch.inference_mode()
def logits(txt):
 ids=t(txt,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
 return m(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
out=[]
for l in open('stimuli.jsonl'):
 r=json.loads(l)
 ia,ib=[t.encode(' '+r[k],add_special_tokens=False) for k in ('A','B')]
 if len(ia)!=1 or len(ib)!=1:continue
 ia,ib=ia[0],ib[0]
 s,w=[logits(r[k]) for k in ('strong','weak')]
 ps,pw=[v.softmax(0)[ia].item() for v in (s,w)]
 rank=1+(s>s[ia]).sum().item()
 row=dict(id=r['id'],ps=ps,pw=pw,rank=rank)
 for cond in ('A','B'):
  for pre in ('strong','weak'):
   z=logits(r[pre]+r['suffix'].format(truth=r[cond]))
   row[cond+'_'+pre]=dict(odds=(z[ia]-z[ib]).item(),greedy=t.decode([z.argmax().item()]))
 out.append(row)
Path('tmp/fp32_baselines.json').write_text(json.dumps(out))
print('Independent FP32 pairs',len(out),flush=True)
