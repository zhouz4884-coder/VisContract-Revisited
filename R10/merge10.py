"""Deterministic local view of two RTN splits. Byte-preserving copy; no answer selection."""
from offline10 import *
def run():
    d=S/'LiveRTM'
    jobs=[S/'LiveRTMa',S/'LiveRTMb']
    env=[rd(p/'env.json')for p in jobs]
    a,b=env
    assert a['gpu']!=b['gpu']and all(a[k]==b[k]for k in ['tag','codec','allow','rules','nr','pool','env','transformers','torch'])
    diag=[]
    for j in (23,24):
        x,y=[rd(p/f'i{j:04d}.json')for p in jobs]
        assert x['j']==y['j']==j and x['src']==y['src']==W['dev'][j]['src']
        for rate in ['1.5','2.0']:
            aa=x['groups'][rate];bb=y['groups'][rate];assert aa['files']==bb['files']
            for k,z in aa['answers'].items():
                u=bb['answers'][k]
                diag.append(dict(j=j,rate=rate,arm=k,full_match=z==u,max_kl_diff=max(abs(a-b)for a,b in zip(z['kl'],u['kl'])),**first_fork(z,u)))
    d.mkdir()
    write(d/'env.json',dict(a,gpu='see split sources',argv=None,segments=env,plan='slots 0..23 first job, 24..47 second job, controls only on slots 23 and 24'))
    records(d,'crosscheck',diag)
    source=[]
    for j in range(48):
        p=jobs[j//24]/f'i{j:04d}.json';raw=p.read_bytes()
        assert json.loads(raw)['src']==W['dev'][j]['src']
        with (d/p.name).open('xb')as out:out.write(raw)
        assert digest(p)==digest(d/p.name)
        source.append(dict(j=j,folder=p.parent.name,sha=digest(p)))
    write(d/'sources.json',source)
    print(len(diag),sum(z['full_match']for z in diag),sum(z['turn']!='none'for z in diag),max(z['max_kl_diff']for z in diag))
if __name__=='__main__':run()