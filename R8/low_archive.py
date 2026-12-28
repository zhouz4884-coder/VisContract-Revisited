"""Compact native-order KV files. A file contains every layout-specific byte required by the decoder."""
import math,json,sys,time,hashlib,struct
from pathlib import Path
import torch,numpy as np
import engine4 as e, visual as v, position_plan as pp,bits,quant,batch8 as bt,dialog_io as dc
from engine4 import Model,digest,write,DT
def read_json(f):return json.loads(Path(f).read_bytes())
def price_env(tag):
    source=v.origin(tag);r=read_json(source);cal=Path('Dev'+tag)/'env.json'
    z=read_json(cal);assert z['fit']['origin']==digest(source)
    assert z['fit']['layouts']==bits.assign(r['prior'],r,z['fit']['cal'])
    assert z['quant']==digest(quant.__file__)and z['solver']==digest(bits.__file__)
    return r,z['fit']['layouts']
def configs(vv,N,pr,plans):
    rows,fee=pp.layouts(vv,pr['policy']['measures'],N)
    p=vv['price'];u=min(p)
    rows['read']=pp.solve(pr['policy']['measures']['read'],[x//u for x in p],(N+15)//16,N,fee//u)
    rows['full']=[N]*len(p)
    cfg={k:[[n,16,16]for n in rows[k]]for k in ['full','flat','last','back','cal','read']}
    cfg.update({'q'+k:[[N,a,b]for a,b in vv0] for k,vv0 in plans.items()})
    return cfg
def encode(p,order,layout,memo):
    m=p.model;v=m.rule;src=len(layout);s=p.end-p.n
    assert p.position_rank==2 and s==int(p.idx[0])and p.start==p.end
    head=[80512,1,m.L,src,s,p.n,p.start,p.position_rank]+v['owner']
    parts=[];charge=0
    for i,(n,kb,vb)in enumerate(layout):
        k,val=p.blocks[i];H,D=k.size(1),k.size(3);assert v['price'][i]==4*H*D
        assert 0<n<=p.n and (kb==vb==16 or (n==p.n and 1<=kb<=5 and 1<=vb<=5))
        head.extend([H,D,n,kb,vb])
        for side,(x,b)in enumerate(((k,kb),(val,vb))):
            part=(i,side,n,b);common=(i,side,'prefix')
            if common not in memo:memo[common]=quant.pack(x[:,:,:s])
            if part not in memo:
                z=x[:,:,s:]
                if b==16:
                    ix=torch.tensor(sorted(order[:n]),dtype=torch.long,device=z.device)
                    memo[part]=quant.pack(z.index_select(2,ix))
                else:
                    sig=(i,side,'src')
                    if sig not in memo:memo[sig]=quant.prepare(z,i,side)
                    memo[part]=quant.encode(memo[sig],i,side,b,True)
            parts.extend([memo[common],memo[part]])
            expected=2*H*n*D if b==16 else quant.rate(D,H,n,b)
            assert len(memo[part])==expected
            charge+=expected
    blob=struct.pack('<'+str(len(head))+'i',*head)+b''.join(parts)
    assert len(blob)==4*len(head)+sum(v['price'])*s+charge
    return blob,charge
def parse(m,blob):
    v=m.rule;magic,ver,L,S,s,N,start,rank=struct.unpack_from('<8i',blob)
    assert (magic,ver,L,S,start,rank)==(80512,1,m.L,len(v['price']),s+N,2)
    assert list(struct.unpack_from('<'+str(L)+'i',blob,32))==v['owner']
    shapes=struct.unpack_from('<'+str(5*S)+'i',blob,32+4*L)
    pos=4*(8+L+5*S);pairs=[]
    def raw(size,h,w,d):
        nonlocal pos
        x=torch.frombuffer(bytearray(blob[pos:pos+size]),dtype=DT).reshape(1,h,w,d).cuda()
        pos+=size;return x
    for i in range(S):
        h,d,n,bk,bv=shapes[5*i:5*i+5]
        assert 4*h*d==v['price'][i] and 0<n<=N
        pair=[]
        for side,b in enumerate((bk,bv)):
            t=raw(2*h*d*s,h,s,d)
            if b==16:y=raw(2*h*d*n,h,n,d)
            else:
                assert b in range(1,6)and n==N
                size=quant.rate(d,h,n,b);y=quant.decode(blob[pos:pos+size],i,side,b,h,n,d,t.device);pos+=size
            pair.append(torch.cat((t,y),2))
        pairs.append(tuple(pair))
    assert len(blob)==pos
    return start,pairs
def replay(m,choices):
    start=choices[0][0];assert all(x[0]==start for x in choices)
    tables=[];bias=[]
    for i in range(len(m.rule['price'])):
        col=[pairs[i]for _,pairs in choices]
        width=max(a.size(2)for a,b in col)
        if len(col)==1:arr=col[0]
        else:arr=tuple(torch.cat([torch.nn.functional.pad(x[t],(0,0,0,width-x[t].size(2)))for x in col],0)for t in (0,1))
        pad=np.zeros((len(col),width),np.float32)
        for j,(a,b)in enumerate(col):pad[j,a.size(2):]=-np.inf
        tables.append(arr);bias.append(torch.tensor(pad,device='cuda',dtype=DT))
    return bt.Replay(m,tables,bias,start)
