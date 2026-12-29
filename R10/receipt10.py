"""Offline reconciliation of local records, readbacks and server receipt, preserving failures."""
from offline10 import *
import collections
def inspect(folder,out):
    d=S/folder;dest=Path(out);dest.mkdir(exist_ok=True,parents=True);assert not any(dest.iterdir())
    src=rd(d/'sources.json');binary=rd(d/'packets.json');large=rd(d/'artifacts.json')
    bad=[];calls=rd(d/'runs.json')
    assert rd(d/'host.json')['sha']==digest(d/'workers.jsonl')
    starts={r['label']:r for r in map(json.loads,(d/'workers.jsonl').read_text().splitlines()) if r['type']=='start'}
    for k,v in src.items():
        f=S/k
        assert f.is_relative_to(S)and '..'not in f.parts
        if not f.exists()or digest(f)!=v:bad.append(k)
    if bad:raise ValueError((len(bad),bad[:10]))
    ok=collections.Counter();counts=collections.Counter();concern=[]
    verified=set();payload=set()
    for k,v in binary.items():
        assert '..'not in Path(k).parts
        job=Path(k).parts[0];counts[job]+=1
        if Path(k).stem==v['sha']:payload.add(k)
    for job in calls:
        name=job['job'];assert name.isalnum()
        job['phase']='A'if job['cmd'][0].startswith(('early10','private10','maina10','rerun10','theory10','pay10'))else'B'
        job['sha']=starts[name]['code'][job['cmd'][0]]
        assert job['cmd']==starts[name]['cmd'] and digest(job['cmd'][0])==job['sha']
        if job['rc'] or name.startswith('Reg')or name.startswith('Old')or name.startswith('Fix'):continue
        for i in range(48):
            meta=S/name/f'i{i:04d}.json'
            if not meta.is_file():continue
            u=rd(meta);tag=name[-1]
            if name.startswith('Cal')or 'tensor'in u:
                assert u['tensor']==large[name+f'/c{i:02d}.pt']['sha']
            if name.startswith(('Second','Live','Deploy')):
                assert u['src']==W['dev'][i]['src']
                for b,z in u.get('results',u.get('groups')).items():
                    base=Path(name)/'files'/str(i)
                    if name.startswith(('Live','Deploy')):base/=b
                    for y in z['files'].values():
                        path=str((base/(y['sha']+'.bin')).as_posix())
                        assert binary[path]==dict(sha=y['sha'],bytes=y['bytes'])
                        verified.add(path);ok[name]+=1
            elif name.startswith('Risk')and 'risk'in u:
                import ast
                for k,v in u['columns'].items():
                    rep=ast.literal_eval(k)
                    f=f"{name}/columns/{i}/"+'c%d_%d_%d_%s.bin'%rep
                    assert binary[f]==dict(sha=v['sha'],bytes=v['bytes'])
                    verified.add(f);ok[name]+=1
            elif name=='QOld':
                assert u['codes_checked'] and u['index']==W['dev'][u['j']]['i']
                for y in u['envelope'].values():
                    f=f"{name}/page{u['j']:03d}/"+y['sha']+'.bin'
                    assert binary[f]==dict(sha=y['sha'],bytes=y['bytes'])
                    verified.add(f);ok[name]+=1
            elif name.startswith('QEight'):
                for receipt in u['layout_cost'].values():
                    for y in receipt:
                        f=f"{name}/page{u['j']:03d}/"+y['sha']+'.bin'
                        assert binary[f]==dict(sha=y['sha'],bytes=y['bytes'])
                        verified.add(f);ok[name]+=1
    risk=[j['job']for j in calls if j['rc']]
    covered=verified|payload
    unfound=[k for k in binary if k not in verified and k.split('/')[0]not in risk]
    if unfound:raise ValueError((len(unfound),unfound[:6]))
    for k,v in large.items():
        if k.endswith('.pt'):
            p=Path(k);ix=int(p.stem[1:]);assert rd(S/p.parent/f'i{ix:04d}.json')['tensor']==v['sha']
    for x in calls:
        x['cmd']=' '.join(x['cmd'])
        assert counts[x['job']]==x['n']
    records(dest,'jobs',calls)
    cost=[]
    for phase in ['A','B']:
        for card in ['0','1']:
            rows=[x for x in calls if x['phase']==phase and x['card']==card]
            cost.append(dict(phase=phase,gpu=card,n=len(rows),fail=sum(bool(z['rc'])for z in rows),card_h=sum(z['seconds']for z in rows)/3600,
                             failed_h=sum(z['seconds']for z in rows if z['rc'])/3600))
    records(dest,'cards',cost)
    c=dict(verified_small=len(src),verified_packets=len(binary),reconciled=len(verified),filename_agreement=len(payload),bytes=sum(v['bytes']for v in binary.values()),
           bytes_failure=sum(v['bytes']for k,v in binary.items()if k.split('/')[0]in risk),
           failed_count=sum(1 for k in binary if k.split('/')[0]in risk),failed=risk,uses=dict(ok),cost=cost)
    write(dest/'totals.json',c);print(c)
if __name__=='__main__':inspect(*sys.argv[1:])