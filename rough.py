"""Early supports. Check whether the number, identity or mass matters for the first 12 layers."""
from pathlib import Path
import sys,time,math,json,torch
import thinstore as t
class Test:
    def __init__(self,page,arms):
        self.p=page;self.arms=arms;self.pre=True;self.mem={};self.flows=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.p
        batch,H,L,D=q.shape;A,B=p.get(i);G,N,_=A.shape
        K=torch.cat([A[None].expand(batch,-1,-1,-1),p.kt[i][None].expand(batch,-1,-1,-1),k],2)
        V=torch.cat([B[None].expand(batch,-1,-1,-1),p.vt[i][None].expand(batch,-1,-1,-1),v],2)
        bias=torch.zeros((batch,1,1,K.shape[2]),device='cuda',dtype=t.DT)
        if i<14:
            if self.pre:
                masks=[];pools=[]
                for j,arm in enumerate(self.arms):
                    if arm in ('ref','copy'):continue
                    variant,span,step=arm.split('_')
                    if i>=int(span):continue
                    if variant.startswith('cut') and i<4:variant='zero'
                    step=int(step);m=math.ceil(N/step)
                    if variant=='zero':
                        masks.append((j,0,0.));continue
                    shift=0.
                    if variant.endswith('bias'):shift=math.log(N/m)
                    if 'pool' in variant:pools.append((j,step,m,None))
                    elif 'anchor' in variant:pools.append((j,step,m,p.order.long()[:m].sort().values))
                    else:pools.append((j,step,m,torch.arange(m,device='cuda').mul(step).add(step//2).clamp_max(N-1)))
                    masks.append((j,m,shift))
                self.mem[i]=masks,pools
            masks,pools=self.mem[i]
            for j,m,shift in masks:
                bias[j,:,:,m:N]=-torch.inf
                if shift:bias[j,:,:,:m]=shift
            for j,step,m,ind in pools:
                if ind is None:
                    for T,x in ((K,A),(V,B)):
                        y=torch.cat([x,x[:,-1:].expand(-1,m*step-N,-1)],1)
                        T[j,:,:m]=y.reshape(G,m,step,D).mean(2)
                else:
                    K[j,:,:m]=A.index_select(1,ind)
                    V[j,:,:m]=B.index_select(1,ind)
        mask=t.mk_mask(batch,L,K.shape[2],[])+bias
        return t.ORIG(mod,q,K,V,mask,**kw)
@torch.inference_mode()
def main():
    name,src,qs,style=sys.argv[1:5]
    d=Path(name);d.mkdir(exist_ok=False);t.write(d/'env.json',dict(**t.env(),script=t.sha(__file__),argv=sys.argv))
    st=time.time();tk,net=t.init()
    arms=['ref','copy','zero_12_1','zero_14_1','anchor_12_4','anchor_12_16','anchorbias_12_16','unif_12_16','unifbias_12_16',
          'cutunifbias_12_16','cutunif_12_16','poolbias_12_16','cutpoolbias_12_16','poolbias_12_64','unifbias_12_64',
          'cutunifbias_14_16','cutunifbias_11_16','cutunifbias_12_8']
    rows=t.questions(qs)
    for j,row in enumerate(rows):
        path=Path(src)/f"{row['index']:03d}_2g128.bin"
        page=t.Page(path);rr=[]
        for ask in row['qs']:
            tokens=t.suffix(tk,ask['q'],style)
            ctl=Test(page,arms);a,f=t.forward(net,tk,page,tokens,arms,ctl)
            assert a['ref']==a['copy'] and torch.equal(f[0],f[1])
            rr.append(dict(key=ask['id'],output=a))
        t.write(d/f'i{j:04d}.json',dict(id=row['id'],N=page.n,B=page.B,bytes=page.length,rows=rr,sha=t.sha(path)))
        print(j+1,round(time.time()-st,2))
    print('completed',len(rows))
if __name__=='__main__':main()
