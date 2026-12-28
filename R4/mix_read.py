"""Decode only actual stored row codes. No image, labels, or full-resolution backup.
Use dense middle-layer K to choose IDs once. Query suffix is never replayed."""
from pathlib import Path
import sys,json,math,torch,struct,time
sys.path.append(str(Path(__file__).resolve().parents[1]))
import packed_read as pr, thinstore as t
from bank import expand,write,DT,sha
class File:
    def __init__(self,path):
        raw=bytearray(Path(path).read_bytes())
        magic,rev,self.n,self.S,self.pos,b,self.g,L,*desc=struct.unpack('<36i',raw[:144])
        assert (magic,rev) in ((781337,2),(781338,3)) and L==28 and self.g==128
        self.bits=[(d>>24) if rev==3 else b for d in desc];self.counts=[d&0xffffff for d in desc]
        self.buf=torch.frombuffer(raw,dtype=torch.uint8).cuda()
        self.length=len(raw);off=144
        def view(shape,tp):
            nonlocal off
            end=off+math.prod(shape)*tp.itemsize
            y=self.buf[off:end].view(tp).reshape(shape);off=end;return y
        self.pt=view((28,2,4,self.S,128),DT)
        self.vals=[];self.B=math.ceil(self.n/4)
        for n,bit in zip(self.counts,self.bits):
            assert bit in (1,2,4)
            self.vals.append([view((4,n,16*bit),torch.uint8),view((4,math.ceil(n/128),128,2),torch.float16),
                    view((4,n,16*bit),torch.uint8),view((4,n,1,2),torch.float16)])
        assert off==len(raw)==self.buf.untyped_storage().nbytes()
    def fetch(self,i,ids=None,ref=False):
        self.bit=self.bits[i]
        return pr.File.fetch(self,i,ids,ref)
    def verify(self):pr.File.verify(self)
class Route:
    def __init__(self,p,mode,ref=False):
        self.p=p;self.mode=mode;self.ref=ref;self.pre=True;self.masks={};self.selected=None;self.reads=0;self.traffic=0
        self.rowcounts=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.p;n=p.counts[i];L=q.shape[-2]
        ids=self.selected if i>14 and n==p.n else None
        A,B=p.fetch(i,ids,self.ref)
        m=A.shape[1]
        K=torch.cat([A[None],p.pt[i,0][None],k],2)
        V=torch.cat([B[None],p.pt[i,1][None],v],2)
        if self.pre:
            self.reads+=m
            self.rowcounts.append((i,n,m,p.bits[i]))
            if i==14 and self.mode not in ('all','nobias'):
                assert n==p.n
                if self.mode=='static':
                    self.selected=(torch.arange(p.B,device='cuda')*4).clamp_max(n-1)
                else:self.selected=t.choose(t.score(q[0],A,K[0,:,m:],kw['scaling']),p.B)
        # Only the early 1/16 block receives multiplicity correction, never on full or query-selected rows.
        bias=n<p.n and self.mode!='nobias' and (i<12 or self.mode=='biaslate')
        key=(m,L,K.size(2),bias)
        if key not in self.masks:
            z=t.mk_mask(1,L,K.size(2),[])
            if bias:z[:,:,:,:m]=math.log(p.n/m)
            self.masks[key]=z
        return t.ORIG(mod,q,K,V,self.masks[key],**kw)
    def address(self):
        total=0
        groups=0 if self.selected is None else int((self.selected//128).unique().numel())
        for i,n,m,bit in self.rowcounts:
            total+=m*(128*bit+16)+2048*(groups if n!=m else math.ceil(n/128))
        return total+self.p.S*2048*28
def answer(net,tk,p,ts,mode,ref=False):
    ctl=Route(p,mode,ref)
    a,f=t.forward(net,tk,p,ts,[mode],ctl)
    return a[mode],f,ctl.reads,ctl.address()
@torch.inference_mode()
def main():
    job,fd,qf,style,choices,lo,hi=sys.argv[1:8]
    out=Path(job);out.mkdir(exist_ok=False)
    write(out/'env.json',dict(**t.env(),script=sha(__file__),core=sha(t.__file__),decode=sha(pr.__file__),argv=sys.argv,qsha=sha(qf)))
    st=time.time();tk,net=t.init();print('loaded',time.time()-st)
    rows=t.questions(qf)[int(lo):int(hi)]
    for off,page in enumerate(rows):
        j=page['index']
        rr=[dict(key=x['id'],output={},reads={},address={}) for x in page['qs']]
        inputs=[t.suffix(tk,x['q'],style) for x in page['qs']]
        costs={}
        for spec in choices.split(','):
            kind,mode=spec.split(':');f=Path(fd)/f'{j:03d}_{kind}.lkv'
            p=File(f);N=p.n;S=p.S
            costs[kind]=dict(N=N,S=S,rows=p.counts,bits=p.bits,bytes=p.length,sha=sha(f))
            if off==0:p.verify()
            for k in mode.split('+'):
                arm=kind+'_'+k
                for idx,ts in enumerate(inputs):
                    y,lg,r,addr=answer(net,tk,p,ts,k)
                    if off==0 and idx==0:
                        z,f2,r2,a2=answer(net,tk,p,ts,k,True)
                        assert z==y and torch.equal(lg,f2) and (r,addr)==(r2,a2)
                    rr[idx]['output'][arm]=y;rr[idx]['reads'][arm]=r;rr[idx]['address'][arm]=addr
            del p
        write(out/f'i{j:04d}.json',dict(id=page['id'],N=N,S=S,rows=rr,cost=costs))
        print(j,round(time.time()-st,2))
    print('completed',len(rows))
if __name__=='__main__':main()
