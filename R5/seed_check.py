"""Four prespecified permutations per image. Exact support counts, primary seed kept unchanged."""
import os,sys,time,math,hashlib,json,zipfile,io
from pathlib import Path
import torch,numpy as np
import low,focus_file as ff,adapters3 as ad,row_trial as rt
from adapters3 import write,sha
@torch.inference_mode()
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False)
    net,proc=ad.load('gemma');file=Path('WMini/env.json');meta=json.loads(file.read_bytes())
    policies,costs=low.policies(meta);policies['calibrated_ring']=policies['calibrated']
    acts=['global5_ring','global5_uniform','global5_tied','calibrated_ring','sqrt_ring']
    policies['global5_tied']=policies['global5']
    weights={f'{arm}{h}':policies[arm] for h in range(4)for arm in acts}
    arms=['bf']+list(weights)+['duplicate']
    weights.update(bf=policies['bf'],duplicate=policies['global5'])
    opts=['sqrt' if x=='global5_ring0' else x for x in arms]
    questions=ff.t.questions('doc_ring96.json')
    write(d/'env.json',dict(**ad.identity(net),script=sha(__file__),argv=sys.argv,row=sha(rt.__file__),source=sha(file),
        archive=sha('doc_ring96.zip'),acts=acts,layout=weights,low=sha(low.__file__)))
    st=time.time()
    with zipfile.ZipFile('doc_ring96.zip') as lib:
        for i,y in enumerate(questions):
            src=y['sha'];raw=lib.read(y['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==src
            im=ff.Image.open(io.BytesIO(raw)).convert('RGB')
            cache,s,e,pos,_,cut=ff.prefix(net,proc,im);assert e-s==256
            seeds=[src]+[hashlib.sha256((src+'coverage'+str(q)).encode()).hexdigest() for q in [1,2,3]]
            perm=[np.random.default_rng(int(u[:16],16)).permutation(256) for u in seeds]
            pack=[];counts={k:np.zeros(256,dtype=int)for k in weights}
            for l,((k,v)) in enumerate(cache):
                independent=[np.random.default_rng(int(hashlib.sha256((u+'layer'+str(l)).encode()).hexdigest()[:16],16)).permutation(256) for u in seeds]
                row=[];sizes=[]
                for key in arms:
                    m=weights[key][l];sizes.append(m);h=int(key[-1]) if key[-1].isdigit() else 0
                    if 'uniform' in key:z=independent[h][:m]
                    elif 'tied' in key:z=perm[h][:m]
                    else:z=perm[h][(np.arange(m)+sum(weights[key][:l]))%256]
                    counts[key][z]+=1
                    row.append(np.pad(np.sort(z),(0,256-m),mode='edge'))
                ix=torch.tensor(np.stack(row),device='cuda')
                m=rt.pack_layer(k,v,ix,s,e,i==0,sizes)
                pack.append((*m,ix,torch.tensor(sizes,device='cuda')))
            for k in weights:
                if 'ring' in k:assert np.ptp(counts[k])<=1
            u=y['qs'][0]
            inp,s1,e1,c=ff.prep(net,proc,im,u['q'],'doc');assert (s1,e1,c)==(s,e,cut)
            tokens=inp['input_ids'][:,cut:].cuda()
            out=rt.generate(net,proc,(cache,s,e,pos),pack,opts,tokens)
            if i==0:assert out==rt.generate(net,proc,(cache,s,e,pos),pack,opts,tokens)
            out['global5_ring0']=out.pop('sqrt')
            write(d/f'i{i:04d}.json',dict(src=src,qid=u['id'],output=out))
            del pack,cache
            print(i+1,round(time.time()-st,2),flush=True)
    assert i==95;print('completed',i+1)
if __name__=='__main__':main()