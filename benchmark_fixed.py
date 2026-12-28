"""Warm, batch-one measured R2 readout with current-layer decoding. No model/image encoding in timed bracket.
Count unique bytes of compressed K/V touched algorithmically, not DRAM transactions.
"""
import json,sys,time,math,statistics
from pathlib import Path
import torch
from bank import sha,write
import thinstore as t
import packed_read as pr,alc
def measure(net,tk,page,tokens,policy,style):
    ctl=alc.Contract(page,policy) if style=='alc' else pr.Single(page,policy)
    arm=[policy]
    t.times();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
    st=time.perf_counter()
    c=t.DynamicCache();x=tokens
    eos=torch.tensor(net.generation_config.eos_token_id,device='cuda').flatten()
    pos=torch.arange(page.pos,page.pos+x.shape[-1],device='cuda').view(1,1,-1).expand(3,1,-1)
    out=[]
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
    try:
        for i in range(24):
            ctl.pre=(i==0)
            z=net.model.language_model(input_ids=x,position_ids=pos,past_key_values=c,use_cache=True,return_dict=True)
            logits=net.lm_head(z.last_hidden_state[:,-1,:]).float()
            x=logits.argmax(-1,keepdim=True)
            done=bool((x==eos[None,:]).any())
            if i==0:tf=time.perf_counter()
            if done:break
            out.append(x[0,0]);pos=pos[:,:,-1:]+1
        end=t.times()
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    peak=torch.cuda.max_memory_allocated()
    ids=ctl.ids
    read=0;logical=0
    for i,n in enumerate(page.counts):
        select=(ids is not None and i>ctl.pivot and n==page.n)
        nn=ids.numel() if select else n
        if select:
            groups=int((ids//page.g).unique().numel())
        elif style=='alc' and n!=page.n:
            groups=int((page.order//page.g).unique().numel())
        else:groups=math.ceil(n/page.g)
        read+=nn*(128*page.bit+2048//page.g)+groups*2048
        if style=='alc' and n!=page.n:read+=n*2
        logical+=nn
    assert logical==ctl.reads
    txt=page.S*28*2048
    v=[int(k) for k in out]
    return dict(ttft=1000*(tf-st),total=1000*(end-st),peak=peak,extra=peak-base,mem0=base,
       page=page.length,content_KV_vis=read,content_KV_nonvis=txt,logical=logical,
       steps=len(v)+int(done),ids=v,eos=done)
@torch.inference_mode()
def main():
    name,qs,n,rounds=sys.argv[1:];d=Path(name);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),alc=sha(alc.__file__),packed=sha(pr.__file__),argv=sys.argv))
    configs=[('lp','full','all'),('lp','two64','all'),('lp','twelve','all'),('lp','twelve','route'),('lp','flat','no_bias'),('alc','m1','all'),('alc','m1','route'),('alc','short','route')]
    tk,net=t.init();start=time.time()
    annotations=t.questions(qs)[:int(n)]
    for j,z in enumerate(annotations):
        tok=t.suffix(tk,z['qs'][0]['q'],'doc')
        obs=[]
        for i in range(len(configs)):
            style,code,policy=configs[(i+j)%len(configs)]
            src=Path('LB32' if style=='lp' else 'CF32')/f"{z['index']:03d}_{code}.lkv"
            ctor=pr.File if style=='lp' else alc.Vault
            base=t.times()
            pg=ctor(src);load=1000*(t.times()-base)
            one=measure(net,tk,pg,tok,policy,style)
            ms=[measure(net,tk,pg,tok,policy,style) for _ in range(int(rounds))]
            assert all(q['ids']==one['ids'] and q['eos']==one['eos'] for q in ms)
            counts=28*(pg.n+pg.S)*2048
            obs.append(dict(tag=code+'-'+policy,kind=style,load_ms=load,ref_bytes=counts,src=sha(src),runs=ms))
            del pg
        write(d/f'i{j:04d}.json',dict(id=z['id'],key=z['qs'][0]['id'],arms=obs))
        print(j+1,round(time.time()-start,2))
    print('completed',len(annotations))
if __name__=='__main__':main()
