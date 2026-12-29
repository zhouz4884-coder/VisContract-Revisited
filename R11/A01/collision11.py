"""Two equal-field counterexamples at the codec input, checked with an independent decoder."""
from pathlib import Path
import numpy as np,struct,hashlib,json,sys
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'R10'),str(ROOT/'R8')]
import codec10 as c,bits
def sid(a):return hashlib.sha256(a).hexdigest()
def check():
    rec={};x=np.zeros((2,128),np.float32)
    q=np.array([1.,-1.]+[0.]*126)
    rows=[]
    for b in [.5,-.5]:
        x[0]=[1+b,1-b]+[.25]*126;x[1]=-x[0]
        v=torch.tensor(x).view(1,1,2,128);mu=torch.zeros(1,1,1,128,dtype=c.DT)
        st=(mu,v,v/v.square().mean(-1,keepdim=True).sqrt())
        ix,u,ls,norm,ip,*_=c.fields(st,4,0,1)
        vals=torch.tensor([1.,-1.]).view(1,1,2,1).expand(1,1,2,128).to(c.DT).contiguous()
        pack={}
        for mode in ('LS','NORM','IP'):
            g,_=c.choose(ls,norm,ip,mode,1,128)
            buf=c.blob(mu)+c.blob(g)+bits.bitpack(ix.byte().numpy(),1)
            decoded=c.parse_side(buf,'cpu',1,2,128,1,4,0,'rot')
            ids=np.unpackbits(np.frombuffer(buf[260:],dtype='u1'),bitorder='little').reshape(2,128)
            signs=np.asarray(bits.codebook(1))[ids];gain=np.frombuffer(buf[256:260],dtype='<f2')
            assert np.array_equal(ids,ix.numpy()[0,0])
            independent=((torch.from_numpy(signs*gain.astype('f4')[:,None])@c.rot(128,4,0,torch.device('cpu')).T).bfloat16())
            assert torch.equal(independent,decoded[0,0])
            raw=buf+c.blob(vals)
            pack[mode]=dict(bytes=len(raw),sha=sid(raw),stream=raw.hex(),decoded=sid(c.blob(decoded)))
        scores=np.r_[x@q,0.];prob=np.exp(scores)/np.exp(scores).sum();rows.append((pack,float(prob[0]-prob[1])))
    assert rows[0][0]==rows[1][0] and np.isclose(rows[0][1],-rows[1][1])
    rec['rot']=dict(interface='rotated pre-quantization rows d=128; no assumption about a BF16 inverse pass',fields=rows[0][0],
      targets=[v for _,v in rows],floor=rows[0][1]**2)
    rows=[]
    for a,b in [(.25,.75),(.75,.25)]:
        k=-torch.ones(1,1,64,128,dtype=c.DT);k[0,0,1:4,0]=torch.tensor([1.,a,b],dtype=c.DT)
        v=torch.zeros_like(k);v[0,0,2,0]=1.;v[0,0,3,0]=-1.
        buf,y,_=c.vrt(k,0,1)
        mu,s=np.frombuffer(buf[:512],dtype='<f2').reshape(2,128,1)
        ids=np.unpackbits(np.frombuffer(buf[512:],dtype='u1'),bitorder='little').reshape(128,64)
        a0=(mu+s*ids).astype('f4').T
        assert np.array_equal(y[0,0].float().numpy(),a0)
        z=torch.cat([k[0,0,:,0].double(),torch.zeros(1)]).softmax(0)
        target=float(z[2]-z[3])
        stream=buf+c.blob(v)
        rows.append((stream,target))
    assert rows[0][0]==rows[1][0] and math.isclose(rows[0][1],-rows[1][1])
    rec['rtn']=dict(interface='min-max one-bit K, fixed BF16 V',stream=rows[0][0].hex(),sha=sid(rows[0][0]),targets=[z for _,z in rows],floor=rows[0][1]**2)
    y=json.loads(Path('tests/cpu_checks.json').read_text(encoding='utf8'))['examples']
    for k in rec:assert abs(rec[k]['floor']-y[k+'_equal_prior_mse_floor'])<1e-12
    return rec
if __name__=='__main__':
    import math
    r=check()
    with Path('tests/collision.json').open('x')as f:json.dump(r,f)
    print([(k,u['targets'],u['floor'])for k,u in r.items()])
