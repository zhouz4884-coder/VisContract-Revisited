"""Audit replay and machine occupancy. Runs in F01 after both independent checks."""
import json,hashlib,csv,datetime,pathlib
from pathlib import Path
Z=Path(__file__).resolve().parent
def read(f):return json.loads((Z/f).read_bytes())
def seal(f,y):
    with (Z/f).open('x',encoding='utf8')as o:json.dump(y,o,ensure_ascii=False,indent=1,allow_nan=False)
def close():
    task=read("technical_replay.json")
    records={}
    count=0
    original=read('run-map.json')
    for card,tags in [('0','QBM'),('1','QNE')]:
        assert 'END ' in (Z/('test'+card+'.log')).read_text(errors='replace')
        for tag in tags:
            d='replayed/'+card+'/'+tag+'/'
            raw=read(d+'summary.json')
            assert raw['all_identical']
            h=read(d+'env.json')
            for u in raw['rows']:
                key=tag+'/'+str(u['j'])+'/'+u['arm']+'/'+u['mode']
                assert key not in records and all(u['same'].values())
                origin=original[tag];source=origin if isinstance(origin,str)else origin[str(u['j'])]
                assert h['device']!=read(source+'/'+tag+'/env.json')['device']
                assert u['checks']['equal_perturbation_max_error']<=1e-12
                records[key]=dict(card=int(card),**u)
                count+=1
    wanted={tag+'/'+j+'/'+a+'/'+s for tag,data in task.items() for j,row in data.items() for a,sides in row.items()for s in ['base']+sides}
    assert set(records)==wanted and count==132
    seal('checks/repeat_summary.json',dict(phase='technical replay, selected postscore. no new task arms',count=count,
               identical=count,all_sha=True,changed_U_variants=85,baselines=47,
               keys='model / anonymous parent / arm / tie side. counter_L/H/both are sums of per-read weighted TV of source change, true movement change, inverse movement change, tested arm change, and nominal movement; no cross-layer interpretation.',
               records=records))
    with (Z/'checks/runtime.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['stage','log','card','job','start_local','end_local','seconds','termination'])
        for name in 'init0 init1 init2a init2b cal0 prb0 prb1 prc0 prc1 prf1 prh1 swf0 rc0 precise cinput main0 main1 test0 test1'.split():
            p=Z/(name+'.log')
            lines=p.read_text(encoding='utf8',errors='replace').splitlines()
            events=[s.split() for s in lines if s.startswith(('BEGIN ','DONE '))]
            for i,fields in enumerate(events):
                kind,st,card,job=fields[:4]
                if kind!='BEGIN':continue
                ok=i+1<len(events) and events[i+1][0]=='DONE'
                end=events[i+1][1] if ok else datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
                sec=(datetime.datetime.fromisoformat(end)-datetime.datetime.fromisoformat(st)).total_seconds()
                stage='main' if name.startswith('main') else 'postscore_replay' if name.startswith('test') else 'preflight'
                w.writerow([stage,name,card,job,st,end,sec,'complete'if ok else 'pilot/log-mtime'])
    print('technical replay count',count,'identical')
if __name__=='__main__':close()