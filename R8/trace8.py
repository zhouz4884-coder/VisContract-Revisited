"""Conditional geometry on the same history. Never needs a reference answer or image."""
from pathlib import Path
import torch,time,json,sys,math
import engine4 as e,archive as arc,dialog_io as chat
from engine4 import Model,digest,write
names=['full','cal','qu33','qcredit']
measures=['total','support','key','value','query','lost','alpha','bound','triangle','overlap','base','mass','conservation','violation']
class Inspect:
    def __init__(self,ctrl,items,s,N,config,order,prev=None):
        self.ctrl=ctrl;self.items=items;self.s=s;self.N=N;self.config=config;self.order=order
        self.prev=prev;self.records=[];self.mem=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        result=self.ctrl(mod,q,k,v,attention_mask,**kw)
        i=self.ctrl.p.model.layers.get(id(mod))
        if i is None:return result
        s=self.s;N=self.N;owner=self.ctrl.p.model.rule['owner'][i]
        pk,pv=self.items[0][1][owner]
        H=q.size(1);h=k.size(1);D=q.size(3);g=H//h
        ask=q[:,:,-1].float().reshape(len(names),h,g,D)*kw['scaling']
        kv=pk[0,:,s:].float();vv=pv[0,:,s:].float()
        text=torch.cat((pk[0,:,:s],k[0]),1).float()
        Z=(ask[:1]@kv.transpose(-1,-2))[0]
        a0=(Z.logsumexp(-1)-(ask[0]@text.transpose(-1,-2)).logsumexp(-1)).sigmoid()
        p=Z.softmax(-1);m0=p@vv
        self.mem.append(p)
        overlap=(torch.minimum(self.prev[i],p).sum(-1) if self.prev is not None else torch.ones_like(a0))
        local=[]
        for j,name in enumerate(names[1:],1):
            n=self.config[name][owner][0]
            kx,vx=(x[0,:,s:].float()for x in self.items[j][1][owner])
            assert kx.size(1)==n
            if n!=N:
                idx=self.order[n];w=Z.index_select(-1,idx);orig=vv.index_select(1,idx)
                mass=p.index_select(-1,idx).sum(-1)
                m1=w.softmax(-1)@orig
            else:w=Z;orig=vv;mass=torch.ones_like(a0);m1=m0
            w2=ask[0]@kx.transpose(-1,-2);proba=w2.softmax(-1)
            m2=proba@orig;m3=proba@vx
            actual=ask[j]@kx.transpose(-1,-2);pn=actual.softmax(-1);m4=pn@vx
            delta=actual-w
            span=delta.amax(-1)-delta.amin(-1)
            dist=torch.linalg.vector_norm
            upper=dist(m1-m0,dim=-1)+2*dist(orig,dim=-1).amax(-1,keepdim=True)*torch.tanh(span/4)+(pn*dist(vx-orig,dim=-1)[:,None]).sum(-1)
            errs=[m4-m0,m1-m0,m2-m1,m3-m2,m4-m3]
            t=torch.cat((self.items[j][1][owner][0][0,:,:s],k[j]),1).float()
            alpha=(actual.logsumexp(-1)-(ask[j]@t.transpose(-1,-2)).logsumexp(-1)).sigmoid()
            wt=a0.square()/a0.square().sum().clamp_min(1.e-24)
            E=lambda x:(wt*x.square().sum(-1)).sum()
            data=[E(x)for x in errs]+[(wt*(1.-mass)).sum(),(alpha-a0).abs().mean(),(wt*upper.square()).sum(),
               (wt*sum(dist(x,dim=-1)for x in errs[1:]).square()).sum(),(wt*overlap).sum(),E(m0),a0.mean(),
               (errs[0]-sum(errs[1:])).abs().max(),(dist(errs[0],dim=-1)-upper).clamp_min(0).max()]
            local.append(torch.stack(data))
        self.records.append(torch.stack(local))
        return result
    def measure(self,suffix):
        m=self.ctrl.p.model;L=len(suffix);b=len(names)
        assert self.ctrl.start+L+24<m.rule['window']
        self.ctrl.maxlen=L;self.ctrl.padding=torch.zeros(b,device='cuda',dtype=torch.long)
        self.ctrl.padmask=torch.zeros((b,L),device='cuda',dtype=e.DT)
        self.ctrl.history=0;self.ctrl.seen=[]
        ts=torch.tensor([suffix],device='cuda').expand(b,-1)
        pos=torch.arange(self.ctrl.start,self.ctrl.start+L,device='cuda')[None].expand(b,-1)
        cache=e.tr.DynamicCache(config=m.net.config.text_config)
        e.functions['sdpa']=self
        try:z=m.net(input_ids=ts,position_ids=pos,past_key_values=cache,use_cache=True,return_dict=True,logits_to_keep=1).logits[:,-1].float()
        finally:e.functions['sdpa']=e.SDPA
        assert len(self.records)==m.L
        a=torch.stack(self.records);assert torch.isfinite(a).all()
        assert float(a[:,:,-2:].max())<.002
        return dict(values=a.cpu().tolist(),top=z.argmax(-1).tolist(),kl=e.kl(z).tolist()),z
@torch.inference_mode()
def run(job,tag):
    m=Model(tag);gone=arc.strip(m)
    dest=Path(job);dest.mkdir(exist_ok=False)
    bank=Path('Bank'+tag);qa=Path('Talk'+tag)
    write(dest/'env.json',dict(**m.env,script=digest(__file__),bank=digest(bank/'env.json'),qa=digest(qa/'env.json'),names=names,
        metrics=measures,protocol=digest('误差分解.md'),argv=sys.argv,gone=gone))
    t0=time.time()
    for i,row in enumerate(arc.read_json('dialog96.json')):
        info=arc.read_json(bank/f'i{i:04d}.json');reply=arc.read_json(qa/f'i{i:04d}.json')
        assert row['sha']==info['src']==reply['src']
        a=bank/f'p{i:04d}'
        packets=[arc.parse(m,(a/(k+'.bin')).read_bytes())for k in names]
        ctl=arc.replay(m,packets)
        ix={n:torch.tensor(sorted(info['order'][:n]),device='cuda')for n,_,_ in info['config']['cal']}
        prev=None;results={}
        for mode in ['first','fixed']:
            own=reply['answers']['full']['first']['y']['text']
            seq=chat.suffix(m,info['sep'],row['qs'][0]['q'],own,row['qs'][1]['q']if mode=='fixed'else None)
            handle=Inspect(ctl,packets,info['s'],info['N'],info['config'],ix,prev)
            results[mode],z=handle.measure(seq)
            if i==0:
                zz=ctl.forward(torch.tensor([seq]*len(names),device='cuda'))[0][:,-1]
                assert torch.equal(z,zz)
            prev=handle.mem
        write(dest/f'i{i:04d}.json',dict(src=row['sha'],index=i,results=results,N=info['N'],qids=info['qids']))
        print(i+1,round(time.time()-t0,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])