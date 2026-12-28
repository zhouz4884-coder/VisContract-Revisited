"""Post-gradient four-state calibration. Only four masks are queried, once per question. No test task labels."""
import json,sys,time,math,zipfile,hashlib,io
from pathlib import Path
import torch
import center as c
cube=c.cube;t=c.t;b=c.b
@torch.inference_mode()
def main():
    job,source,qs,netid,count,plan=sys.argv[1:7]
    masks=list(map(int,plan.split(',')))
    assert len(masks)==4 and len(set(x.bit_count() for x in masks))==1
    d=Path(job);d.mkdir(exist_ok=False)
    net,proc=c.getmodel(netid);tk=proc.tokenizer
    stop=net.generation_config.eos_token_id
    if isinstance(stop,int):stop=[stop]
    b.write(d/'env.json',dict(**b.env(),script=b.sha(__file__),argv=sys.argv))
    rows=t.questions(qs)[:int(count)];start=time.time()
    with zipfile.ZipFile(source) as ar:
        meta=json.loads(ar.read('index.json'))
        for i,r in enumerate(rows):
            item=meta[r['index']];assert item['id']==r['id']
            raw=ar.read(item['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==item['sha']
            im=b.Image.open(io.BytesIO(raw)).convert('RGB')
            cache,s,e,pos=c.prefix(net,proc,im);m=math.ceil((e-s)/16)
            x,ok,_=c.a.feats(cache,s,e,torch.float32)
            order=c.a.block(x,ok,[m]).sort().values
            data=cube.compressed(cache,s,e,order)
            ask=r['qs'][0];ts=t.suffix(tk,ask['q'],'doc')
            h=cube.teacher(net,cache,ts,pos,4,stop)
            # Teacher, four fixed candidates and a no-op replay. No graph generation across candidate positions.
            seq=torch.cat([ts,ts.new_tensor([h])],1)
            allids=torch.tensor([0]+masks+[masks[0]],device='cuda')
            ctl=cube.Switch(cache,s,e,data,m,allids)
            pp=torch.arange(pos,pos+seq.size(1),device='cuda').view(1,1,-1).expand(3,len(allids),-1)
            t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
            try:
                y=net.model.language_model(input_ids=seq.expand(len(allids),-1),position_ids=pp,use_cache=False,return_dict=True)
                z=net.lm_head(y.last_hidden_state[:,ts.shape[1]-1:]).float()
            finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
            assert torch.equal(z[1],z[-1])
            lp=z.log_softmax(-1);kl=(lp[0].exp()*(lp[0]-lp[1:-1])).sum(-1).clamp_min(0)
            b.write(d/f'i{i:04d}.json',dict(qid=ask['id'],history=h,loss=dict(zip(map(str,masks),kl.mean(-1).tolist())),
                   values=dict(zip(map(str,masks),kl.tolist())),duplicate=True))
            del data,cache
            print(i,round(time.time()-start,2),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()