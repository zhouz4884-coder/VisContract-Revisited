"""Identify split-vs-native drift under constant vision features and matched prefix, changing only text execution."""
from pathlib import Path
import time,torch,json,sys,os
import engine3 as e
from engine3 import Model,Read,ORIG,functions,write,digest
class Full:
    def __init__(self,m):self.m=m;self.log=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.m.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        n=q.size(2)
        mask=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)[None,None]
        if attention_mask is not None:
            z=attention_mask[...,:n]
            ok=z if z.dtype==torch.bool else z==0
            assert bool((ok==(mask==0)).all()),(i,z.shape)
        kw.pop('is_causal',None)
        self.log.append(i)
        return ORIG(mod,q,k,v,mask,is_causal=False,**kw)
def compare(x,y):
    a=x.double();b=y.double()
    return dict(err=float((a-b).abs().max()),kl=float((a.softmax(-1)*(a.log_softmax(-1)-b.log_softmax(-1))).sum()),same=bool(x.argmax()==y.argmax()))
def diagnose(m,r):
    f,idx,end=m.prepare(r);seq=f['input_ids'].size(1)-end
    seen=[];hooks=[]
    def inspect(mod,x):seen.append(x[0][:,-seq:].float().clone())
    for layer in m.lm.layers:hooks.append(layer.input_layernorm.register_forward_pre_hook(inspect))
    def call(fn):
        seen.clear();v=fn();assert len(seen)==m.L,len(seen)
        return v,torch.stack(seen)
    def forward():return m.net(**f,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
    try:
        dense,dh=call(forward);p=m.capture(r);p.check()
        assert torch.equal(p.native_score,dense)
        explicit=Full(m);functions['sdpa']=explicit
        try:ex,eh=call(forward)
        finally:functions['sdpa']=ORIG
        assert len(explicit.log)==m.L
        fn=lambda:Read(p,[[]]).forward(p.suffix)[0][0,-1]
        cut,sh=call(fn);assert torch.equal(cut,fn())
        base0=(dh[0]-sh[0]).abs().max().item()
        out=dict(embedding_gap=base0,native_cut=compare(dense,cut),native_explicit=compare(dense,ex),explicit_cut=compare(ex,cut),
            top=[int(z.argmax())for z in [dense,ex,cut]],max_per_layer=(dh-sh).abs().amax((1,2)).tolist(),
            rms_per_layer=(dh-sh).square().mean((1,2)).sqrt().tolist(),separated=(eh-sh).abs().amax((1,2)).tolist())
    finally:
        for h in hooks:h.remove()
    return out
@torch.inference_mode()
def main():
    name,tag=sys.argv[1:3];d=Path(name);d.mkdir(exist_ok=False);m=Model(tag)
    a=[json.loads(q.read_bytes())for q in sorted(Path('Main'+tag).glob('i*.json'))];assert len(a)==192
    targets=set((q['set'],q['index'])for q in a if not q['control']['top_same']or q['control']['kl_to_native']>.1)
    profile=set((label,i)for label,i in targets)
    for label,i in targets:profile.add((label,(i+1)%96))
    for label in ('doc','chart'):profile.update((label,k)for k in (0,1))
    profile=sorted(profile);write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,target=sorted(targets),sample=profile))
    st=time.time();rows={}
    for mode in ('bf','float'):
        if mode=='float':
            m.lm.float();m.net.lm_head.float()
            torch.cuda.empty_cache()
        for label,ix in profile:
            r=next(e.iterate(label,ix,ix+1))
            z=diagnose(m,r)
            k=(label,ix)
            rows.setdefault(k,dict(qid=r['qid'],src=r['source'],set=label,index=ix,flagged=k in targets))[mode]=z
            print(mode,label,ix,z['embedding_gap'],z['top'],z['native_cut']['kl'],round(time.time()-st,1),flush=True)
    for i,k in enumerate(profile):write(d/f'i{i:04d}.json',rows[k])
    print('completed',len(rows))
if __name__=='__main__':main()