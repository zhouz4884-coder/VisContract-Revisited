"""Build matched, separately serialized variants from the same image encoding.
Model receives images only, no questions or answers. Reference branch is separate."""
import sys
import io,zipfile,time,hashlib,json,math
from pathlib import Path
import layerbank as lb
import bank as b
import v2_probe as a
import torch
from contract_file import convert
@torch.inference_mode()
def main():
    src=Path('textvqa_confirm96.zip')
    assert b.sha(src)=='9d72f7e87dba2b1a878d09a158ee7c57fbe0f0ef10db03664ec6dd54269ca769'
    start,stop=map(int,sys.argv[1:3])
    d=Path('F'+str(start));d.mkdir(exist_ok=False)
    cf=Path('CF96');dp=Path('LB96')
    cf.mkdir(exist_ok=True);dp.mkdir(exist_ok=True)
    b.write(d/'env.json',dict(**b.env(),script=b.sha(__file__),args=sys.argv))
    net,proc=b.model();t=time.time()
    styles=['twelve','flat','full']
    with zipfile.ZipFile(src) as z:
        pictures=json.loads(z.read('index.json'));assert len(pictures)==96
        for j in range(start,stop):
            r=pictures[j];data=z.read(r['id']+'.jpg');assert r['sha']==hashlib.sha256(data).hexdigest()
            im=b.Image.open(io.BytesIO(data)).convert('RGB')
            cache,s,e,pos=b.prefix(net,proc,im);N=e-s
            assert N>64
            x,ok,_=a.feats(cache,s,e,torch.float32)
            checkpoints=[math.ceil(N*(1-.85)),math.ceil(N*.25)]
            old=a.block(x,ok,checkpoints)
            f=d/f'{j:03d}_2g64.bin'
            z1=b.persist(f,cache,old,s,e,pos,2,64,j==start)
            q=convert(f,cf/f'{j:03d}',['m1','short','long','m0'])
            stops=sorted(set(checkpoints+[math.ceil(N/16),lb.flatsize(N,2,128)]))
            new=a.block(x,ok,stops)
            z2=lb.save_many(dp,j,styles,cache,new,s,e,pos)
            b.write(d/f'{j:03d}.json',dict(index=j,id=r['id'],orig=(e+1)*2048*28,sha=r['sha'],baseline=z1,alc=q,compact=z2))
            print(j,round(time.time()-t,1),flush=True)
            del cache,x,old,new
    print('completed',stop-start)
if __name__=='__main__':main()
