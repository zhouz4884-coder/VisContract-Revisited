import sys,json,time,torch,hashlib,os
from pathlib import Path
import core9 as c,engine4 as e,c9math as h,low_archive as ar,physical as ar3
from engine4 import digest,Model
def seq(z):return hashlib.sha256(z.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
@torch.no_grad()
def main(job,tag):
    root=Path(job);root.mkdir(exist_ok=False);m=Model(tag);w=m.rule
    c.write(root/'env.json',dict(**c.stamp(m,__file__),math=digest(h.__file__)))
    L=c.anchors(tag,54);rr=h.readers(next(c.pages(m,'smoke')))[1]
    for j,p in enumerate(c.pages(m,'smoke')):
        start=c.cuda()
        ctl=h.Capture(p,p.full,rr)
        x=torch.tensor([p.seq(0)],device='cuda')
        y=ctl.run(x,1)
        t1=c.cuda();z=h.forward(p,x,1);assert torch.equal(y,z)
        assert rr==[14,19,24,29,34]
        post=[[16,16]for _ in w['price']]
        other=h.Capture(p,p.full,rr);other.run(x,1)
        assert all(torch.equal(ctl.q[i],other.q[i])for i in rr)
        W=h.bucket(y.double().softmax(-1),7)
        t2=c.cuda();z0,qq,al,J,err=h.jacobian(p,x,1,p.layout(L),rr,W)
        t3=c.cuda();assert torch.equal(z0,h.forward(p,x,1,L))
        null=h.Capture(p,p.layout(L),delta={24:torch.zeros(1,x.size(1),m.net.config.text_config.num_attention_heads,512,device='cuda')}).run(x,1)
        assert torch.equal(null,z0)
        f=root/f'page{j:02d}.bin'
        stats=p.archive(L,f)
        time_write=c.cuda()-t3
        for k in ('qu33','qcredit'):
            q=p.bank(k)
            for i,(n,a,b) in enumerate(p.meta['config'][k]):
                assert n==p.N and all(torch.equal(r,u) for r,u in zip(p.kv(i,(a,b)),q[i]))
        t4=c.cuda();seqs=[]
        for n in ('full','qcredit','cal'):
            handle=ar3.Archive(m,[((p.N,p.s,p.start,2),p.bank(n),0)],x)
            a,b=handle.generate()
            if n=='full':assert torch.equal(a,z)
            txt=b[0]['text'];handle.p.suffix=torch.tensor([p.seq(1,txt)],device='cuda')
            c1,d=handle.generate()
            seqs.append([n,b[0],d[0]])
        t5=c.cuda()
        later=h.Capture(p,p.layout(L),watch=[24],delta={29:torch.ones(1,x.size(1),m.net.config.text_config.num_attention_heads,512,device='cuda')*.25})
        yp=later.run(x,1)
        assert torch.equal(qq[24],later.q[24])
        entry=dict(index=p.idx,src=p.src,shape=list(x.shape),cost=stats,post_l2=float((yp-z0).norm()),teacher=p.teacher(),gens=seqs,
          secs=dict(first=t1-start,repeat=t2-t1,seven=t3-t2,codec_and_check=time_write,double3=t5-t4),full=seq(y),anchor=seq(z0),
          err={str(i):float(err[i])for i in rr},peak=int(torch.cuda.max_memory_allocated()),history=[c.identity(q)for q in p.histories()])
        c.write(root/f'i{j:04d}.json',entry)
        print(j,p.idx,entry['secs'],entry['peak'],flush=True)
    print('completed',j+1)
if __name__=='__main__':main(*sys.argv[1:])