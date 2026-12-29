from pathlib import Path
import os,json,time
import core9 as c
def run():
    d=Path('Weights9');d.mkdir()
    jobs=c.read('predictions.json')['methods']
    for tag in 'ENBMQ':
        if tag!='Q':
            name=jobs[tag]['repo'];root=Path('models')/name
            files=c.read('catalog/'+name+'.json')['files']
            targets={k:(v['Size'],v['Sha256'])for k,v in files.items()if k.endswith('.safetensors')}
        else:
            h=c.read('Qfixed/env.json');root=Path(os.environ['DISK'])/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct'/h['model']
            targets={k:(v,None)for k,v in h['weights'].items()}
        t=time.monotonic();r={}
        for k,(n,h)in targets.items():
            p=root/k;assert p.stat().st_size==n
            v=c.digest(p)
            r[k]=dict(size=n,hash=v,original_hash=h)
            assert h is None or v==h,(tag,k)
        assert r
        c.write(d/(tag+'.json'),r)
        print(tag,len(r),sum(v['size']for v in r.values()),round(time.monotonic()-t,2),flush=True)
    print('completed',5)
if __name__=='__main__':run()