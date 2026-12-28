"""Disjoint development pages. Identify how much information is available before a first answer.
All arms use the same stored source. Does not measure a deployment / memory-constrained implementation.
"""
from pathlib import Path
import sys,os,hashlib,io,zipfile,json,math,time,platform
from types import SimpleNamespace
import torch
import v2_probe as a
v=a.v
def scan(cache,full,q,p,s,e,b,layers):
    answer={};L=q.shape[-1]
    def hook(mod,qq,k,val,attention_mask=None,*args,**kw):
        z=v.original(mod,qq,k,val,attention_mask,*args,**kw)
        if qq.shape[2]==L and mod.layer_idx in layers:
            assert k.shape[-2]==s+b+1+L
            A=k.shape[1];H=qq.shape[1]
            key=torch.cat((full[mod.layer_idx][0],k[:,:,-L:]),2)[0].float()
            score=(qq.float().reshape(A,H//A,L,-1)@key[:,None].transpose(-1,-2))*kw.get('scaling',qq.shape[-1]**-.5)
            score[...,-L:]+=attention_mask[...,-L:].float()
            assert mod.layer_idx not in answer
            answer[mod.layer_idx]=score.softmax(-1)[...,s:e].mean((1,2))
        return z
    v.ALL_ATTENTION_FUNCTIONS['sdpa']=hook
    try:
        _,_,lg=a.ask(q,p,cache,['probe'],s,b,1)
    finally:v.ALL_ATTENTION_FUNCTIONS['sdpa']=v.observe
    assert sorted(answer)==list(layers)
    return v.rank(torch.stack([answer[l] for l in layers]),5),lg
def run(z,row,i):
    raw=z.read(row['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==row['sha']
    img=a.Image.open(io.BytesIO(raw)).convert('RGB')
    f,p,s,e,base=a.prefix(img,row);n=e-s
    count=[math.ceil(n*(1-.85)),math.ceil(n*.25),math.ceil(n*.32)]
    b=count[1];d=b//16
    x,ok,scale=a.feats(base,s,e,torch.float32)
    _,ok2,scale2=a.feats(base,s,e,torch.float64)
    assert torch.equal(ok,ok2)
    torch.testing.assert_close(scale.double(),scale2,rtol=1e-5,atol=1e-5)
    order=a.block(x,ok,count)
    if i<2:assert torch.equal(order,a.block(x,ok,count))
    heads=base[0][0].shape[1]
    def expand(y):return y[None,None].expand(v.LAY,heads,-1)
    parent=expand(order[:b]);old=a.gather(base,{'old':parent},s,e)
    q=f['input_ids'][:,e+1:];pos=p[:,:,e+1:]
    four=(3,10,17,24)
    # The primary four-layer score is fixed BEFORE computing full-K references.
    r,lg=scan(old,base,q,pos,s,e,b,four)
    assert v.LAY==28
    def ids(m,random=False):
        g=m.mean((0,1));inside=torch.zeros(n,dtype=torch.bool,device='cuda');inside[order[:b]]=True
        keep=order[:b][v.index(g[order[:b]])[:b-d]]
        if random:g=torch.rand(n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(20261227+i))
        new=v.index(g.masked_fill(inside,-torch.inf))[:d]
        assert not inside[new].any()
        return expand(torch.cat((keep,new)))
    thin=ids(r);rand=ids(r,True)
    assert torch.equal(thin[...,:b-d],rand[...,:b-d])
    one,g1=scan(old,base,q,pos,s,e,b,(14,))
    all_scores,g2=scan(old,base,q,pos,s,e,b,range(v.LAY))
    assert torch.equal(lg,g1) and torch.equal(lg,g2)
    assert torch.equal(r,all_scores[list(four)]) and torch.equal(one,all_scores[14:15])
    tbl={'repeat':parent,'four':thin,'random':rand,'one':ids(one),'shared':ids(all_scores),
        'fresh':v.index(all_scores)[...,:b],'no_change':parent.clone()}
    # Substitute an unrestricted shared rerank as an additional simple control, avoiding per-head extra IDs.
    tbl['all_four']=expand(v.index(r.mean((0,1)))[:b])
    preds,_,cmp=a.ask(q,pos,a.gather(base,tbl,s,e),list(tbl),s,b,v.args.tokens,i<1)
    assert preds['repeat']==preds['no_change'] and torch.equal(cmp[0],cmp[6])
    c,_,h=a.ask(q,pos,old,['parent'],s,b,v.args.tokens)
    assert torch.equal(lg,h)
    y,_,_=a.ask(q,pos,base,['full'],s,n,v.args.tokens)
    larger=expand(order)
    t,_,_=a.ask(q,pos,a.gather(base,{'large':larger},s,e),['large'],s,count[-1],v.args.tokens)
    preds.update(c);preds.update(y);preds.update(t)
    stat=dict()
    for name,ii in tbl.items():
        hit=torch.zeros(n,dtype=torch.bool,device='cuda');hit[order[:b]]=True
        new=~hit[ii]
        stat[name]=dict(replaced=new.float().sum(-1).mean().item(),union_new=int(ii[new].unique().numel()))
        if name in ['four','one','random','shared']:assert stat[name]['union_new']==d
    meta=dict(parent_batch_equal=c['parent']==preds['repeat'],same_batch_equal=True,score_replay_equal=True)
    if i<4:
        meta['native_ids']=v.native_check(f);meta['native_full']=meta['native_ids']==preds['full']['ids']
    return dict(key=row['id'],img=row['sha'],B=b,N=n,d=d,B_large=count[-1],stats=stat,control=meta,order=order[:b].tolist(),preds=preds)
@torch.inference_mode()
def main():
    o=Path(sys.argv[1]);o.mkdir(exist_ok=False);t=time.time()
    d=v.D/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5'
    model=dict(revision=d.name,src=v.sha(a.__file__),runner=v.sha(__file__),shared_src=v.sha(v.__file__),raw=v.sha('vo27.zip'),
               python=sys.version,platform=platform.platform(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
               gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),pkgs={k:a.version(k) for k in ('torch','transformers','pillow','numpy')},
               n=27,dtype=str(v.dt),budget=.25,block=16,configs={f.name:v.sha(f) for f in d.glob('*.json')},weights={f.name:f.stat().st_size for f in d.glob('*.safetensors')})
    v.write(o/'env.json',model);torch.manual_seed(20261227);a.fixture()
    v.proc=v.AutoProcessor.from_pretrained(str(d),local_files_only=True,max_pixels=3072*28*28)
    v.net=v.Qwen2_5_VLForConditionalGeneration.from_pretrained(str(d),local_files_only=True,use_safetensors=True,
          dtype=v.dt,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    v.args=SimpleNamespace(tokens=24);v.lm=v.net.model.language_model;v.LAY=len(v.lm.layers);v.stop=v.net.generation_config.eos_token_id
    if isinstance(v.stop,int):v.stop=[v.stop]
    v.eos=torch.tensor(v.stop,device='cuda');v.ALL_ATTENTION_FUNCTIONS['sdpa']=v.observe
    print('loaded',round(time.time()-t,1),flush=True)
    with zipfile.ZipFile('vo27.zip') as z:
        rows=json.loads(z.read('index.json'));assert len(rows)==27
        for i,row in enumerate(rows):
            r=run(z,row,i);v.write(o/f'i{i:04d}.json',r)
            print(i+1,round(time.time()-t,1),r['N'],r['control']['parent_batch_equal'],r['control'].get('native_full'),round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
    print('completed',27,flush=True)
if __name__=='__main__':main()
