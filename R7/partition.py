"""Within-query partition replacement. All endpoints share the same arithmetic at every shared reader."""
import torch,json,math,sys,time
from pathlib import Path
from engine4 import Model,Read,ORIG,info,iterate,digest,write
from reader import design
def rules(d):
    c=d['consumers'];peak=d['selected']
    scheme=dict(thin=({},'ss'))
    for scope,ids in [('peak',[peak]),('group',c)]:
        for kind in ('ff','fs','sf','uniform','roll'):scheme[scope+'_'+kind]=({i:kind for i in ids},'ss')
    scheme['writer_sf']=({c[0]:'sf'},'ss');scheme['end_sf']=({c[-1]:'sf'},'ss')
    scheme['duplicate']=scheme['peak_sf']
    return {label:[mapping.get(i,default)for i in c]for label,(mapping,default)in scheme.items()}
class Restore(Read):
    def __init__(self,p,d,opts):
        super().__init__(p,[[d['prev']]for _ in opts])
        self.users=d['consumers'];self.tests=[]
        self.slices={}
        for j,c in enumerate(self.users):
            self.slices[c]={t:torch.tensor([k for k,z in enumerate(opts.values())if z[j]==t],device='cuda',dtype=torch.long)
                for t in ('ff','fs','sf','ss','uniform','roll')if any(z[j]==t for z in opts.values())}
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i not in self.slices:return super().__call__(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen)
        self.seen.append(i)
        p=self.p;B,H,L,D=q.shape;heads=k.shape[1];group=H//heads
        pk,pv=p.blocks[i];s=p.end-p.n
        assert s==p.end-p.idx.numel()and k.size(2)==self.history+L
        Q=q.float().reshape(B,heads,group*L,D)*kw['scaling']
        vk=pk[:,:,s:].float();vv=pv[:,:,s:].float()
        tk=torch.cat([pk[:,:,:s].expand(B,-1,-1,-1),k],2).float()
        tv=torch.cat([pv[:,:,:s].expand(B,-1,-1,-1),v],2).float()
        text=Q@tk.transpose(-2,-1)
        if L>1:text[...,-L:]+=torch.full((L,L),-torch.inf,device='cuda').triu_(1).repeat(group,1)
        visual=Q@vk.transpose(-2,-1)
        ix=p.keep-s;sub=visual.index_select(-1,ix);sv=vv.index_select(2,ix)
        lt=text.logsumexp(-1,keepdim=True)
        lf=visual.logsumexp(-1,keepdim=True);ls=sub.logsumexp(-1,keepdim=True)+math.log(p.n/p.m)
        af=(lf-lt).sigmoid();a0=(ls-lt).sigmoid()
        t=text.softmax(-1)@tv;w=visual.softmax(-1)
        mf=w@vv;ms=sub.softmax(-1)@sv
        ff=t+af*(mf-t);ss=t+a0*(ms-t)
        z=ss.clone()
        for a,ids in self.slices[i].items():
            if a=='ss':continue
            if a in ('ff','fs','sf'):
                val=ff if a=='ff'else t+af*(ms-t)if a=='fs'else t+a0*(mf-t)
                update=val.index_select(0,ids)
            else:
                if a=='uniform':u=vv.mean(-2,keepdim=True)
                else:u=w.index_select(0,ids)@vv.roll(p.n//2,dims=-2)
                base=t.index_select(0,ids)
                update=base+af.index_select(0,ids)*(u-base)
            z.index_copy_(0,ids,update)
        if self.history==0:
            # Direct concatenated softmax check, independent of the partition normalizers.
            def direct(a,b):
                prob=torch.cat((text[:1],a[:1]),-1).softmax(-1)
                return prob@torch.cat([tv[:1],b],2)
            err=(direct(visual,vv)-ff[:1]).abs().max()
            err2=(direct(sub+math.log(p.n/p.m),sv)-ss[:1]).abs().max()
            self.tests.append(torch.stack([err,err2,af[0].mean(),a0[0].mean(),(mf[0]-ms[0]).norm(dim=-1).mean()]))
        return z.view(B,H,L,D).transpose(1,2).contiguous().to(q.dtype),None
@torch.inference_mode()
def main(job,key):
    d=design(key);opts=rules(d)
    dest=Path(job);dest.mkdir(exist_ok=False);m=Model(key);st=time.time()
    write(dest/'env.json',dict(**m.env,script=digest(__file__),helper=digest('reader.py'),protocol=digest('读者机制.md'),design=d,rules=opts,argv=sys.argv))
    for j,r in enumerate(iterate('doc',0,96)):
        p=m.capture(r);p.check();assert p.end-p.n==int(p.idx[0])
        ctl=Restore(p,d,opts);z,y=ctl.generate()
        ix=list(opts).index('peak_sf');assert torch.equal(z[ix],z[-1])and y[ix]==y[-1]
        tests=torch.stack(ctl.tests);assert torch.isfinite(tests).all()and tests.size(0)==len(d['consumers'])
        assert tests[:,:2].max()<.002,tests[:,:2]
        if j==0:
            a,b=Restore(p,d,opts).generate();assert torch.equal(a,z)and b==y
        write(dest/f'i{j:04d}.json',dict(src=p.src,index=j,inputs=info(p),qid=r['qid'],answers=dict(zip(opts,y)),duplicate=True,checks=tests.cpu().tolist()))
        print(j+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':main(*sys.argv[1:])