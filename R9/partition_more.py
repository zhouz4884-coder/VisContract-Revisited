"""Two by two read intervention. No reference input is sent to a compressed arm."""
from pathlib import Path
import torch,sys
import batch8 as bt,archive,low_archive as ar,engine4 as e
import c9math as h,core9 as c
from transport9 import configure
from ip9 import obtain
# all rows except full and end are physically LS; baseline, end and duplicate use the unmodified kernel
NAMES='full old end mass shape joint no_op cc00 cc10 cc01 cc11 at4 at9 att4 att9 old_copy full_copy'.split()
class Partition(bt.Replay):
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        i=self.p.model.layers.get(id(mod))
        if i not in self.gs:return y,w
        B,H,T,D=q.shape;hh=k.size(1);assert hh==2 and B==17 and H%hh==0
        s=self.s
        x=q.float().reshape(B,hh,H*T//hh,D)*kw['scaling']
        k0,v0=self.saved[0][i];k1,v1=self.saved[1][i];assert torch.equal(v0,v1)
        assert torch.equal(k0[:,:,:s],k1[:,:,:s])
        def visual(key):
            zz=x@key[:,:,s:].transpose(-2,-1).float()
            return zz.softmax(-1)@v0[:,:,s:].float(),zz.logsumexp(-1,keepdim=True)
        m0,l0=visual(k0);m1,l1=visual(k1)
        K=torch.cat((k0[:,:,:s].expand(B,-1,-1,-1),k),2).float()
        V=torch.cat((v0[:,:,:s].expand(B,-1,-1,-1),v),2).float()
        tx=(x@K.transpose(-1,-2)).view(B,H,T,-1)
        if T>1:tx[:,:,:,-T:]+=torch.full((T,T),-torch.inf,device='cuda').triu_(1)
        tx[:,:,:,s:s+self.maxlen]+=self.padmask[:,None,None,:].float()
        tx=tx.reshape(B,hh,H*T//hh,-1)
        t=tx.softmax(-1)@V;lt=tx.logsumexp(-1,keepdim=True)
        a=(l0-lt).sigmoid();b=(l1-lt).sigmoid()
        def fmt(z):return z.view(B,H,T,D).transpose(1,2)
        mass=fmt((b-a)*(m0-t));shape=fmt(a*(m1-m0));joint=mass+fmt(b*(m1-m0))
        old=fmt(t+a*(m0-t))
        delta={3:mass,4:shape,5:joint,6:fmt(a*(m0-m0)),11:mass if i==self.gs[0] else None,12:mass if i==self.gs[-1] else None,
               13:shape if i==self.gs[0] else None,14:shape if i==self.gs[-1] else None}
        out=y.clone()
        for ix,add in delta.items():
            if add is not None:out[ix]=(y[ix].float()+add[ix]).to(y.dtype)
        for ix,z in zip([7,8,9,10],[old,old+mass,old+shape,old+joint]):out[ix]=z[ix].to(y.dtype)
        assert torch.equal(out[6],y[6])and torch.isfinite(out).all()
        self.err.append((i,float((old[1]-y[1].float()).abs().max()),float((old[2]+joint[2]-y[2].float()).abs().max())))
        return out,w
def fixed(ctrl,ids):
    T=len(ids);ctrl.maxlen=T
    ctrl.padding=torch.zeros(17,dtype=torch.long,device='cuda')
    ctrl.padmask=torch.zeros((17,T),dtype=e.DT,device='cuda')
    return ctrl.forward(torch.tensor([ids]*17,device='cuda'))[0][:,0]
@torch.no_grad()
def run(job,tag):
    configure();m=e.Model(tag);d=Path(job);d.mkdir();removed=archive.strip(m)
    c.write(d/'env.json',dict(**c.stamp(m,__file__),removed=removed,names=NAMES,
       source=c.digest('Factor'+tag+'/env.json'),plan=c.digest('mechanism_replay.zh.md')))
    for j,p in enumerate(c.pages(m,'side')):
        t0=c.cuda();folder=Path('Factor'+tag);row=c.read(folder/f'i{j:04d}.json')
        assert row['src']==p.src
        g=m.rule['sources']['global'][:-1]
        label=str(int(sum(m.rule['price'])/min(m.rule['price'])*2.5))+'-old_'
        blobs=[]
        for suffix in ('ls','all'):
            loc=folder/'files'/str(p.idx)/(label+suffix+'.bin')
            assert c.digest(loc)==row['files'][label+suffix]['sha']
            blobs.append(ar.parse(m,loc.read_bytes()))
        pairs=[(b if i in g else a)for i,(a,b)in enumerate(zip(blobs[0][1],blobs[1][1]))]
        pk=dict(ls=blobs[0],private=(p.start,pairs))
        packets=[(p.start,p.full)if n in ['full','full_copy']else pk['private'if n=='end'else'ls']for n in NAMES]
        ctrl=ar.replay(m,packets);ctrl.__class__=Partition
        ctrl.saved=[pk[k][1]for k in ('ls','private')];ctrl.s=p.s;ctrl.err=[];ctrl.gs=g
        x,z=p.histories();z1,u=ctrl.answer_rows([x]*len(NAMES));z2=fixed(ctrl,z)
        own=[p.seq(1,q['text'])for q in u];_,v=ctrl.answer_rows(own)
        for a,b in [(0,16),(1,15),(1,6)]:
            assert u[a]==u[b]and v[a]==v[b]and torch.equal(z1[a],z1[b])and torch.equal(z2[a],z2[b])
        ans={}
        for i,k in enumerate(NAMES):
            ans[k]=dict(first=u[i],own=v[i],own_history=c.identity(own[i]),kl=[float(h.loss(t[0],t[i]))for t in (z1,z2)])
        c.write(d/f'i{j:04d}.json',dict(index=p.idx,src=p.src,qids=p.meta['qids'],answers=ans,common=[c.identity(x),c.identity(z)],
            errors=ctrl.err,elapsed=c.cuda()-t0,peak=torch.cuda.max_memory_allocated()))
        print(j,p.idx,round(c.cuda()-t0,1),flush=True)
    print('completed',j+1)
if __name__=='__main__':run(*sys.argv[1:])