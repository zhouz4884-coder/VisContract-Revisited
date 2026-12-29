"""Verify forecast bindings for an equal-byte Q9 diagnostic. No model or answer labels."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def audit(path,reference=None):
    path=Path(path)
    if path.is_dir():
        e=read(path/'env.json')
        rows=[read(p)for p in sorted(path.glob('i*.json'))]
        forecasts={p.name:p.read_bytes()for p in path.glob('pred*.json')}
    else:
        x=read(path);e=x['env'];rows=x['items']
        forecasts={k:(json.dumps(q,ensure_ascii=False,indent=1)).encode('utf8') for k,q in x.get('forecasts',{}).items()}
    assert e['equal']==h(P/'q9_equal.py') and e['driver']==h(P/'q9_run.py')
    assert e['core']==h(P/'q9_core.py')and e['codec']==h(P/'q9_codec.py')
    assert e['split']==h(P/'split.json')and e['indices']==read(P/'split.json')[e['stage']]
    assert [r['index']for r in rows]==e['indices']and len(set(r['src']for r in rows))==len(rows)
    if reference:
        reference=Path(reference)
        assert h(reference/'env.json')==e['source_env']
    for ij in ('00','10','01','11'):
        lay=['3']*28
        lay[11],lay[15]=('23','32') if ij[0]=='0'else('32','23')
        lay[19]='23'if ij[1]=='0'else'32'
        assert lay==e['layouts']['grid'+ij]
    assert e['placeholder']['grid11']==e['layouts']['grid10']
    metrics=[];checks=[]
    for j,r in enumerate(rows):
        if reference:
            file=reference/f'i{j:04d}.json';old=read(file)
            assert h(file)==r['ref_sha'] and old['src']==r['src']and old['codes']['codes_sha']==r['codes_sha']
        n=r['n']
        side=lambda b:4*(2*128+2*n+128*n*b//8)
        expected=25*2*side(3)+3*(side(2)+side(3))
        assert all(r['bytes']['grid'+k]==expected for k in ('00','01','10','11'))
        assert len(r['turns'])==2
        for u,t in enumerate(r['turns']):
            if reference:assert old[('first','second')[u]]['history_sha']==t['history_sha']
            p=f'pred{j:04d}_{u}.json';pre=None
            if p in forecasts:
                raw=forecasts[p];pre=json.loads(raw)
                assert hashlib.sha256(raw).hexdigest()==t['forecast']
                assert pre['history_sha']==t['history_sha'] and pre['schedule'][0]==e['placeholder'] and pre['schedule'][1]==e['arms']
            if path.is_dir():assert pre is not None
            assert t['head']['qhash']['grid00']==t['head']['qhash']['after']
            checks.append(dict(index=r['index'],turn=u+1,src=r['src'],n=n,peak=r['peak'],elapsed=t['elapsed'],
                top_agree=t['top_agree'],forecast_checked=pre is not None,bytes=expected,history=t['history_sha']))
            for mode,q in t['grids'].items():
                if pre:assert all(q[k]==v for k,v in pre['pre'][mode].items())
                assert abs(q['g0']-(q['l10']-q['l00']))<1e-9
                assert abs(q['g1']-(q['l11']-q['l01']))<1e-9
                assert abs(q['gamma']-q['g1']+q['g0'])<1e-9
                assert abs(q['R']-q['l11']+q['pred'])<1e-9
                assert abs(q['gamma']-q['Gkl']-q['R'])<1.e-9
                metrics.append(dict(index=r['index'],turn=u+1,mode=mode,**q))
    per=pd.DataFrame(metrics)
    pages=per.groupby(['index','mode']).mean(numeric_only=True).drop(columns=['turn']).reset_index()
    avg=pages.groupby('mode').mean(numeric_only=True).drop(columns=['index']).reset_index()
    return dict(turns=per,controls=pd.DataFrame(checks),pages=pages,means=avg)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('dest');p.add_argument('--reference')
    a=p.parse_args();z=audit(a.src,a.reference)
    d=Path(a.dest);d.mkdir(exist_ok=False)
    for k,f in z.items():f.to_csv(d/(k+'.csv'),index=False)
    print('records',len(z['controls']),'forecast files checked',int(z['controls'].forecast_checked.sum()),'top matches',int(z['controls'].top_agree.sum()))
    print(z['means'].to_string(index=False))

