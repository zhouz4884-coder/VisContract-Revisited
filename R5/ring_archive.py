"""Serialize a balanced 5+29 Gemma-3 layout from post-projector BF16 features; reader holds one standalone file."""
from pathlib import Path
import torch,time,os,sys,json,hashlib,numpy as np
import projected2 as pj,focus_file as ff
from focus_file import b,ad,t,fmt,sha,write
@torch.inference_mode()
def main():
    job,model,task=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    if 'PHASE_MEM'in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    src=Path('ProjectG' if task=='build'else 'WRing')
    old=json.loads((src/'env.json').read_bytes())
    net,proc=ad.load(model)
    for name in ('visual','vision_tower','multi_modal_projector'):
        if hasattr(net.model,name):delattr(net.model,name)
        assert not hasattr(net.model,name)
    torch.cuda.empty_cache()
    meta=ad.identity(net)
    for key in ('adapter','engine','codec','revision','weights','cfg','name'):assert meta[key]==old[key]
    phases=[i for i,u in enumerate(net.config.text_config.layer_types) if u=='full_attention']
    assert phases==[5,11,17,23,29]
    write(d/'env.json',dict(**meta,argv=sys.argv,script=sha(__file__),origin=sha(src/'env.json'),prefix=sha(ff.__file__),fmt=sha(fmt.__file__),
                        projector=sha(pj.__file__),phases=phases,visual_removed=True))
    st=time.time()
    for j in range(384):
        page=src/f'p{j:04d}'
        if task=='build':
            info=json.loads((page/'manifest.json').read_bytes());im=info['src']
            blob=(page/'projected.bin').read_bytes();assert pj.digest(blob)==info['projection_hash']
            view=pj.assemble(blob,net);dest=d/f'p{j:04d}';dest.mkdir()
            ring=np.random.default_rng(int(im[:16],16)).permutation(256)
            pos=0;cover=np.zeros(256);plan=[]
            for i in range(net.L):
                m=256 if i in phases else 16;ids=ring[(np.arange(m)+pos)%256];pos=(pos+m)%256
                if m<256:cover[ids]+=1
                plan.append((str(m),None if m==256 else torch.tensor(np.sort(ids),device='cuda')))
            assert cover.min()==1 and cover.max()==2 and cover.sum()==464
            data=fmt.save(dest/'ring.bin',view.cache,6,262,262,plan,{})
            assert data['bytes']==1944252
            del view
            obj=dict(src=im,set=info['set'],index=info['index'],file=data,coverage=[int((cover==v).sum()) for v in [1,2]])
            write(dest/'manifest.json',obj)
            write(dest/'queries.json',json.loads((page/'queries.json').read_bytes()))
        else:
            info=json.loads((page/'manifest.json').read_bytes());stream=page/'ring.bin'
            assert sha(stream)==info['file']['sha']
            bank=fmt.File(stream);assert bank.length==info['file']['bytes'] and list(bank.ns)==info['file']['counts']
            results=[]
            for q in json.loads((page/'queries.json').read_bytes()):
                assert set(q)=={'qid','tokens'}
                ids=torch.tensor([q['tokens']],device='cuda')
                ans,_=ff.answer(net,proc,bank,ids)
                if j==0:assert ans==ff.answer(net,proc,bank,ids)[0]
                results.append(dict(qid=q['qid'],y=ans))
            del bank
            obj=dict(**info,rows=results)
        write(d/f'i{j:04d}.json',obj)
        print(j+1,round(time.time()-st,1),flush=True)
    print('completed',j+1)
if __name__=='__main__':main()