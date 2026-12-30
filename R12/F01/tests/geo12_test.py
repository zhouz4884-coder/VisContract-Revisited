"""No model downloads, no data loader. CPU synthetic coverage for R12."""
import torch,json,numpy as np
import sys,tempfile
from pathlib import Path
from types import SimpleNamespace as B
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import geo12 as geo
torch.set_num_threads(1)
torch.manual_seed(6123012)
def fixture(extreme=False):
    K=2;H=6;D=16;N=259;S=3;T=5
    a=lambda *s:torch.randn(1,*s).bfloat16()
    full=[(a(K,N+S,D),a(K,N+S,D)) for s in range(2)]
    if extreme:
        for k,v in full:k[:,:,:,0]=1
    plan=dict(owner=[0,1,1],groups=[[0],[1]],glob=[0,1],readers=[[0],[1,2]])
    layers=[B(self_attn=B(o_proj=torch.nn.Linear(H*D,11,bias=True).bfloat16()))for _ in range(3)]
    p=B(s=S,N=N,start=N+S,full=full,model=B(tag='B',lm=B(layers=layers),rule=dict(owner=plan['owner'],full=[0,1,2])))
    caps=[{i:(a(H,T,D).float(),a(K,T,D),a(K,T,D))for i in range(3)}for u in range(2)]
    if extreme:
        for cc in caps:
            for q,k,v in cc.values():
                k[:,:,:,0]=1;q[:,:,:,0]=-4500
    def mod(x,side,value):
        y=x.clone()
        y[:,:,S:]=((x[:,:,S:].float()*value)+(0.1 if side else 0.)).bfloat16()
        if extreme and not side:y[:,:,:,0]=1
        return y
    packets={name:[tuple(mod(side,i,g[i])for i,side in enumerate(pair))for pair in full]
            for name,g in [('00',(.6,.5)),('11',(.8,.7)),('G',(.9,.5))]}
    return p,caps,plan,packets
def main():
    maxf=0.;maxd=0.
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d:
        for stress in (False,True):
            p,caps,plan,pk=fixture(stress)
            for codec in ('rot','rtn'):
                for layout in ('12','21','A22_K1','A22_V1'):
                    packs=pk.copy()
                    if codec=='rtn'or layout=='A22_V1':packs.pop('G')
                    if layout=='A22_K1':packs={k:{1:v[1]}for k,v in packs.items()}
                    out=Path(d)/f'{stress}{codec}{layout}.npz'
                    x=geo.collect(p,caps,plan,layout,packs,(1.25,1.5),codec=codec,j=0,dest=out,archive_sha='a'*64,
                                  histories=['b'*64,'c'*64],C={str(i):[-.1,.3]for i in range(3)},chunk=3)
                    maxf=max(maxf,x['audit']['fp32_ratio']['max']);maxd=max(maxd,x['audit']['fp64_ratio']['max'])
                    with np.load(out,allow_pickle=False)as z:
                        a=z['data'];meta=json.loads(str(z['meta']))
                        assert a.shape[:2]==(2,3 if layout in ('12','21')else 2)
                        assert meta['j']==0 and x['page']['BF']['E']==0.
                        assert x['iso']['L']==x['page']['ISO_L']['E']
                        # Explicit 1-head reference with chronological scores.
                        r=meta['readers'][0];s=plan['owner'][r]
                        q,k,v=caps[0][r]
                        q=q[0,:,-1].contiguous().reshape(k.size(1),-1,k.size(-1))
                        def read(K,V):
                            # Keep the FP32 dot shapes fixed before the independent joint softmax.
                            kk=torch.cat([K[0,:,:p.s],k[0]],1)
                            tx=(q@kk.float().transpose(-1,-2))[0,0]
                            z=(q@K[0,:,p.s:].float().transpose(-1,-2))[0,0]
                            vv=torch.cat([V[0,0],v[0,0]])
                            return torch.cat([tx[:p.s],z,tx[p.s:]]).double().softmax(-1)@vv.double()
                        u=read(*p.full[s]);y=read(pk['00'][s][0],p.full[s][1])
                        err=float((y-u).square().sum())
                        actual=a[0,0,meta['labels'].index('ISO_L'),0,meta['fields'].index('E')]
                        np.testing.assert_allclose(actual,err,rtol=1e-10,atol=1e-10)
    print('PASS CPU synthetic common-query geometry, 16 packet/layout cases',maxf,maxd)
if __name__=='__main__':main()

