"""Second decoder using NumPy bit strides and independent K or V axis slicing. No labels."""
from base10 import *
import numpy as np,struct
def decode_bfloat(x):
    return (x.astype(np.uint32)<<16).view(np.float32)
def pkt(f):
    a=f.read_bytes()
    fmt,version,L,S,s,n,start,rank=struct.unpack_from('<8i',a)
    assert version==1 and fmt==100064 and start==s+n and rank==2
    offset=4*(8+L+5*S);rows={}
    for i in range(S):
        h,d,N,k,v=struct.unpack_from('<5i',a,4*(8+L+5*i));assert N==n
        for q,b in enumerate([k,v]):
            offset+=s*h*d*2
            if b==16:
                raw=np.frombuffer(a,np.dtype('<u2'),count=h*d*n,offset=offset)
                offset+=2*h*d*n
                rows[i,q]=decode_bfloat(raw).reshape(h,n,d)
            else:
                r=h*(n if q else d);w=d if q else n;g=(w+63)//64;z=r*g
                params=np.frombuffer(a,'<f2',2*z,offset).astype('f4').reshape(2,r,g,1);offset+=4*z
                bits=np.frombuffer(a,'u1',z*8*b,offset);offset+=z*8*b
                m,sc=params
                idx=np.zeros((r,g,64),dtype='uint8')
                for j in range(b):
                    col=bits[j*z*8:(j+1)*z*8].reshape(r,g,8)
                    for bit in range(8):idx[:,:,bit::8]|=((col>>bit)&1)<<j
                tail=r*(64*g-w)*(5-b)//8
                assert not any(a[offset:offset+tail]);offset+=tail
                assert (idx.reshape(r,-1)[:,w:]==0).all()
                rows[i,q]=(b,idx,m,sc)
    assert offset==len(a)
    return rows
def main():
    d=Path('RTVerify');d.mkdir()
    for tag in 'BM':
        out=[]
        for j in [0,24]:
            job='LiveRTB'if tag=='B'else 'LiveRTM'+('a'if j==0 else 'b')
            r=rd(f'{job}/i{j:04d}.json');assert r['src']==W['dev'][j]['src']
            for rate in ['1.5','2.0']:
                maps=r['groups'][rate]['files'];pl=rd(('RiskRTB2'if tag=='B'else'RiskRTM')+'/'+rate+'/pool.lock.json')['layouts']
                def load(name):
                    k=key(pl[name])+'_RTN' if name!='BF16'else name
                    f=Path(job)/'files'/str(j)/rate/(maps[k]['sha']+'.bin')
                    assert digest(f)==maps[k]['sha'];return pkt(f)
                full=load('BF16')
                for name in ['J','F','CF_RTN'if rate=='1.5'else'K2V2']:
                    rows=load(name)
                    for (src,q),(b,ix,m,a) in rows.items():
                        x=full[src,q]
                        if not q:x=x.transpose(0,2,1)
                        g=ix.shape[1];n=x.shape[-1];w=x.reshape(-1,n)
                        padded=np.pad(w,((0,0),(0,g*64-n)),constant_values=np.nan).reshape(ix.shape)
                        mn=np.nanmin(padded,-1,keepdims=True);mx=np.nanmax(padded,-1,keepdims=True)
                        step=((mx-mn)/np.float32(2**b-1)).astype('<f2').astype('f4')
                        step=np.where((mx>mn)&(step==0),np.float32(2.**-24),step)
                        assert (mn.astype('<f2').astype('f4')==m).all()and (step==a).all()
                        calc=np.clip(np.rint((padded-m)/np.where(a==0,1.,a)),0,2**b-1)
                        calc=np.where(np.isnan(calc)|(a==0),0,calc)
                        assert not np.count_nonzero(ix!=calc),(tag,j,rate,name,src,q)
                        err=((ix*a+m).reshape(-1,g*64)[:,:n]-w)
                        out.append(dict(j=j,rate=rate,tag=tag,layout=name,src=src,side=q,b=b,values=int(w.size),matches=int(w.size),relative=float((err**2).sum()/(w*w).sum())))
        write(d/(tag+'.json'),out)
        print(tag,len(out),sum(x['values']for x in out),flush=True)
    print('completed',2)
if __name__=='__main__':main()