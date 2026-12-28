"""Bind all local raw reports to a read-only server snapshot. Ignore incomplete stages only for a checkpoint run."""
from pathlib import Path
import json,sys,hashlib,collections,re
import choose,rules
from probe_summary import P,R,sha,j
from manifest_gpu import jsonsum
def envsum(obj):
    return hashlib.sha256((json.dumps(obj,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
def main(f,final=False):
    p=Path(f);server=json.loads(p.read_bytes());locks=server['locks']
    out=dict(server=sha(p),timestamp=server['generated'],scripts={},selection={},stages={},files={},pending=[])
    for k,x in server['source'].items():
        a=next((v for v in [P/k,P.parent/k,P.parent/'R4'/k,P/'Phi3核查'/k] if v.exists() and sha(v)==x),None)
        assert a,k
        out['scripts'][k]=x
    for t,a in locks.items():
        w=choose.choose(j('Cal'+t)['items'])
        assert all(w[k]==a['body'][k]for k in w if k not in ('c_normalized',)),t
        out['selection'][t]=a['file']
    assert len(locks)==7
    sizes={'Cal':12,'Val':51,'Task':219,'Chart':128,'Cover':115,'Patch':51,'Flow':83,'Reverse':83,'Precision':163,'Source':83,'Post':107,'Code':163,'Robust':79,'Edge':107,'Row':288,'Count':168,'Gain':168,'Tune':12,'Phase':96,'RouteFix':96,'Exact':10,'Project':384,'Joint':384,'Replay':384,'Low':384,'Confirm':96,'Seed':96,'WRin':384,'RRin':384,'Single':96,'SourceFix':83,'Audit':10}
    known=set(server['source'].values())
    for name,rc in server['stages'].items():
        raw=R/(name+'.json');key=name[:-1]
        if not raw.exists():
            out['pending'].append(name)
            if final and rc['n']==sizes[key]:raise AssertionError('missing completed '+name)
            continue
        v=j(name);env=v['env'];items=v['items']
        assert rc['n']==len(items)==sizes[key],name
        assert rc['env']==envsum(env),('env',name)
        assert rc['items']==jsonsum(items),('items',name)
        for k in ('code','adapter','engine','codec','aux','scanner','script','schedule_code','fit_code','post','probe','scan','row','solver','prefix'):
            if k in env:assert env[k] in known,(name,k)
        for k in ('choice','lock'):
            if type(env.get(k))==str:assert env[k]==locks[name[-1]]['file'],(name,k)
        if key not in ('Count','Tune','Gain','Audit','Exact','Replay','Project','Joint','Low','RRin','WRin','Confirm'):
            assert len({z['qid']for z in items})==len(items)
            if key!='Cal':
                overlap={z['image']for z in j('Cal'+name[-1])['items']}&{z.get('image',z.get('src'))for z in items}
                assert not overlap,(name,overlap)
        out['stages'][name]=dict(n=len(items),raw=sha(raw))
    for name,rc in server['readers'].items():
        t=name[1:];writer=server['writers']['W'+t]
        if not (R/('Files'+t+'.json')).exists():
            out['pending'].append(name)
            if final:raise AssertionError(name)
            continue
        v=j('Files'+t)
        assert writer['n']==rc['n']==len(v['items'])==(384 if t=='Mini' else 96 if t=='Final' else 168)
        assert envsum(v['writer'])==writer['env'] and envsum(v['env'])==rc['env']
        assert v['env']['source']==writer['env'] and v['writer']['choice']==locks['G' if t in ('Mini','Final') else t]['file']
        for i,page in enumerate(v['items']):
            assert page['evidence']=={f'i{i:04d}.json':rc['items'][i],'page.json':writer['evidence'][i]['page'],'reference.json':writer['evidence'][i]['ref']}
        out['files'][t]=dict(pages=len(v['items']),raw=sha(R/('Files'+t+'.json')))
    dest=R/(p.stem+'_verified.json')
    dest.write_text(json.dumps(out,indent=1)+'\n')
    print(p.name,sha(p),len(out['scripts']),'scripts',len(out['stages']),'stages',len(out['files']),'independent archives, pending',out['pending'])
if __name__=='__main__':main(sys.argv[1],'--final' in sys.argv[2:])