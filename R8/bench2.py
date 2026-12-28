"""Paired file and runtime check for the 2-bit cost crossing. Same 24 documents as the first timing study."""
import sys,json,torch,time,hashlib
from pathlib import Path
import engine4 as e,visual as v,low_archive as codec,dialog_io as dc,timed
from timed import pj
plans=['fisher','joint_rate','u22']
@torch.inference_mode()
def build(job):
    d=Path(job);d.mkdir(exist_ok=False)
    m=e.Model('B');a=Path('LowB/env.json');source=json.loads(a.read_bytes())
    assert source['deps']['low_archive.py']==e.digest(codec.__file__)
    e.write(d/'env.json',dict(**m.env,script=e.digest(__file__),source=e.digest(a),codec=e.digest(codec.__file__),
        questions=e.digest('dialog96.json'),image=e.digest('dialog96.zip'),plans=plans))
    for j,sha,im,qs in dc.cases('dialog96',0,24):
        # No question is rendered or passed to the model here.
        p,x,b=v.capture(m,im,sha,'doc');order=list(range(p.n));memo={}
        target=d/f'p{j:04d}';target.mkdir()
        records={}
        for k in plans:
            opt=source['fit']['layouts'][k]
            data,charge=codec.encode(p,order,[[p.n,i,j0]for i,j0 in opt],memo)
            path=target/(k+'.bin')
            with path.open('xb')as fp:fp.write(data)
            records[k]=dict(charge=charge,bytes=len(data),sha=hashlib.sha256(data).hexdigest())
        assert len({x['bytes']for x in records.values()})==1
        e.write(d/f'i{j:04d}.json',dict(index=j,src=sha,N=p.n,s=p.end-p.n,records=records))
        print(j+1,flush=True)
    print('completed',24)
@torch.inference_mode()
def run(job):
    m=timed.load();timed.a.parse=codec.parse
    src=Path('TinyWrite');pjroot=Path('PJBuildB')
    d=Path(job);d.mkdir(exist_ok=False)
    order0=plans+['projection']
    e.write(d/'env.json',dict(script=e.digest(__file__),timed=e.digest('timed.py'),codec=e.digest(codec.__file__),
          camera=e.digest('PJBuildB/env.json'),source=e.digest('TinyWrite/env.json'),repetitions=2,methods=order0,
          params=sum(t.numel()for t in m.net.parameters()),tag='B',device=torch.cuda.get_device_name()))
    def one(k,ix,qs):
        if k!='projection':return timed.runone(m,src/f'p{ix:04d}'/(k+'.bin'),qs)
        a,ident=pj.timing(m,pjroot/f'p{ix:04d}.bin',qs)
        return dict(trials=a,bytes=ident[0],sha=ident[1])
    docs=json.loads(Path('dialog96.json').read_bytes())
    for j,row in enumerate(docs[:24]):
        if j==0:
            for k in order0:one(k,0,row['qs'])
        order=order0[j%4:]+order0[:j%4];out={}
        for group in (order,order[::-1]):
            for k in group:
                obs=one(k,j,row['qs'])
                if k not in out:out[k]=dict(bytes=obs['bytes'],sha=obs['sha'],trials=[])
                assert out[k]['sha']==obs['sha']
                out[k]['trials'].append(obs['trials'])
        e.write(d/f'i{j:04d}.json',dict(index=j,src=row['sha'],qids=[w['id']for w in row['qs']],records=out,order=order))
        print(j+1,flush=True)
    print('completed',24)
if __name__=='__main__':
    job=sys.argv[1]
    (build if job=='TinyWrite'else run)(job)