"""Same hardware, same no-encoder model, independent reload per request; wall-clock micro-measurements."""
import sys,os,json,torch,hashlib,time,math
from pathlib import Path
import archive as a,engine4 as e,dialog_io as dc
sys.path.insert(0,str(Path('Projection').resolve()))
import projection as pj
from engine4 import digest,write
def load():
    m=pj.loaded_reader();m.L=m.rule['n'];m.layers={id(y.self_attn):i for i,y in enumerate(m.net.model.language_model.layers)}
    assert len(m.layers)==m.L
    return m
def runone(m,f,qs):
    own=None;trials=[];identity=None
    for turno,q in enumerate(qs):
        z=time.perf_counter()
        # B formatter uses an end-of-image marker; it is part of the native processor, not question content.
        suffix=dc.suffix(m,[258882],qs[0]['q'],own,q['q']if turno else None)
        prompt_ms=(time.perf_counter()-z)*1000
        m0,t0=pj.before()
        blob=f.read_bytes();t1=time.perf_counter()
        packet=a.parse(m,blob);ctl=a.replay(m,[packet])
        L=len(suffix);ctl.maxlen=L;ctl.padding=torch.zeros(1,dtype=torch.long,device='cuda')
        ctl.padmask=torch.zeros(1,L,dtype=e.DT,device='cuda')
        x=torch.tensor([suffix],device='cuda');out=[];cache=None;history=0
        for j in range(24):
            y,cache=ctl.forward(x,cache,history);history+=x.size(1)
            if not j:first=y[0,-1]
            x=y[0,-1].argmax().view(1,1);n=x.item()
            if not j:t2=pj.tick()
            if n in m.ends:break
            out.append(n)
        value=pj.render(m,out,len(out)<24);t3=pj.tick()
        peak=pj.peak(m0);stamp=(len(blob),pj.sha(blob))
        if identity is not None:assert stamp==identity
        identity=stamp
        trials.append(dict(qid=q['id'],y=value,prompt_ms=prompt_ms,disk_ms=(t1-t0)*1e3,first_ms=(t2-t0)*1e3,
                  total_ms=(t3-t0)*1e3,gpu_first_ms=(t2-t1)*1e3,gpu_total_ms=(t3-t1)*1e3,peak=peak,resident=m0,
                  steps=len(out)+int(value['eos']),suffix=L,length=packet[0]+L,first_sha=pj.tensor_sha(first)))
        own=value['text']
        del x,y,cache,packet,ctl,first,blob
    return dict(bytes=identity[0],sha=identity[1],trials=trials)
@torch.inference_mode()
def bench(name):
    d=Path(name);d.mkdir(exist_ok=False);m=load();src=Path('BankB')
    methods=['cal','qu33','qcredit','full']
    write(d/'env.json',dict(bench=digest(__file__),core=digest('Projection/project_core.py'),engine=digest('engine4.py'),
          projection=digest('Projection/projection.py'),archive=digest('archive.py'),executor=digest('batch8.py'),
          source=digest(src/'env.json'),data=digest('dialog96.json'),methods=methods,tag='B',device=torch.cuda.get_device_name(),
          resident=torch.cuda.memory_allocated(),params=sum(v.numel()for v in m.net.parameters()),repeats=2,warmup=1))
    docs=json.loads(Path('dialog96.json').read_bytes())
    for i,row in enumerate(docs[:24]):
        p=src/f'p{i:04d}';out={}
        if not i:
            for k in methods:runone(m,p/(k+'.bin'),row['qs'])
        order=methods[i%4:]+methods[:i%4]
        for ks in [order,order[::-1]]:
            for k in ks:
                val=runone(m,p/(k+'.bin'),row['qs'])
                if k not in out:out[k]=dict(bytes=val['bytes'],sha=val['sha'],trials=[])
                assert out[k]['sha']==val['sha']
                out[k]['trials'].append(val['trials'])
        write(d/f'i{i:04d}.json',dict(index=i,src=row['sha'],qids=[q['id'] for q in row['qs']],records=out,order=order))
        print('done',i+1,flush=True)
    print('completed',24)
if __name__=='__main__':
    name=sys.argv[1]
    if name=='KVBench':bench(name)
    else:
        mode='build'if 'Build'in name else 'read'
        sys.argv=['Projection/projection.py',mode,name,'--hi','24','--source','PJBuildB','--repeats','2']
        pj.main()