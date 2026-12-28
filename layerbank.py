"""R2 standalone compact writer. Codes for removed rows are never serialized. No ID array is needed for already rotated self-contained keys."""
from pathlib import Path
import sys,json,math,time,os,struct,io,zipfile,hashlib
import torch
import bank as b, v2_probe as a
def bytesv(n,bits,g):
    return n*(128*bits + 2048//g)+2048*math.ceil(n/g)
def goal(n):return [math.ceil(n/16)]*12+[n]*16
def flatsize(n,bb,g):
    y=sum(bytesv(i,bb,g) for i in goal(n))
    return max(k for k in range(n+1) if 28*bytesv(k,bb,g)<=y)
def support(n,style):
    flat=flatsize(n,2,128)
    if style=='flat':return [flat]*28
    if style=='twelve':return goal(n)
    if style=='ten':return [math.ceil(n/16)]*10+[n]*18
    if style=='full' or style=='one' or style=='two64' or style=='bf':return [n]*28
    if style=='skip':return [0]*11+[n]*17
    raise ValueError(style)
def parameters(style):return (16,128) if style=='bf' else (1,64) if style=='one' else (2,64) if style=='two64' else (2,128)
def raw(x):return x.contiguous().cpu().view(torch.uint8).numpy().tobytes()
def encode(x,bit,g,is_key,debug=False):
    if bit==16:return raw(x)
    z,m,u=b.codec(x,bit,g,is_key)
    if debug:
        assert torch.equal(u,b.unpack_codes(z,bit)) and torch.isfinite(m).all()
        y=b.expand(z,m,bit,g,is_key)
        assert torch.isfinite(y).all()
    return raw(z)+raw(m)
def save_many(d,i,styles,cache,order,s,e,pos):
    n=e-s;S=s+1;out={}
    base=b''.join(raw(torch.cat([x[0,:,:s],x[0,:,e:]],dim=1)) for pair in cache for x in pair)
    assert len(base)==S*2048*28
    memo={}
    for st in styles:
        ns=support(n,st);bits,g=parameters(st)
        header=struct.pack('<36i',781337,2,n,S,pos,bits,g,28,*ns)
        path=d/f'{i:03d}_{st}.lkv'
        tm=time.perf_counter()
        dig=hashlib.sha256()
        with path.open('xb') as f:
            f.write(header);f.write(base)
            dig.update(header);dig.update(base)
            for l,count in enumerate(ns):
                if count==0:continue
                key=(l,count,bits,g)
                if key not in memo:
                    ids=order[:count].sort().values if count<n else None
                    if ids is not None:assert len(ids)==count
                    part=[]
                    for j in (0,1):
                        x=cache[l][j][0,:,s:e]
                        if ids is not None:x=x.index_select(1,ids)
                        part.append(encode(x,bits,g,j==0,i==0))
                    body=b''.join(part)
                    assert len(body)==(bytesv(count,bits,g) if bits!=16 else count*2048)
                    if bits!=16:memo[key]=body
                else:body=memo[key]
                f.write(body);dig.update(body)
        out[st]=dict(bytes=path.stat().st_size,rows=ns,sha=dig.hexdigest(),codec=[bits,g])
    return out
@torch.inference_mode()
def main():
    name,archive,sty,limit=sys.argv[1:5]
    styles=sty.split(',');d=Path(name);d.mkdir(exist_ok=False)
    b.write(d/'env.json',dict(**b.env(),argv=sys.argv,writer=b.sha(__file__),bundle=b.sha(archive)))
    net,proc=b.model();t=time.time();print('loaded')
    with zipfile.ZipFile(archive) as z:
        rows=json.loads(z.read('index.json'))[:int(limit)]
        for j,it in enumerate(rows):
            data=z.read(it['id']+'.jpg');assert hashlib.sha256(data).hexdigest()==it['sha']
            torch.cuda.reset_peak_memory_stats();m0=torch.cuda.memory_allocated()
            torch.cuda.synchronize();start=time.perf_counter()
            im=b.Image.open(io.BytesIO(data)).convert('RGB')
            cache,s,e,pos=b.prefix(net,proc,im)
            torch.cuda.synchronize();after=time.perf_counter()
            x,ok,_=a.feats(cache,s,e,torch.float32);n=e-s
            stops=sorted(set([max(s for s in support(n,st) if s<n) for st in styles if any(0<s<n for s in support(n,st))]))
            if any(k>math.ceil(n/16) for k in stops):stops=sorted(set(stops+[math.ceil(n*(1-.85)),math.ceil(n/4)]))
            order=a.block(x,ok,stops)
            torch.cuda.synchronize();pick=time.perf_counter()
            sizes=save_many(d,j,styles,cache,order,s,e,pos)
            b.write(d/f'{j:03d}.json',dict(id=it['id'],image_sha=it['sha'],N=n,S=s+1,start=pos,raw_bytes=(n+s+1)*2048*28,
               prefill_ms=1000*(after-start),rank_all_ms=1000*(pick-after),sizes=sizes,order=order.tolist(),peak_excess=torch.cuda.max_memory_allocated()-m0))
            del cache,im,x,order
            print(j+1,round(time.time()-t,1),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()
