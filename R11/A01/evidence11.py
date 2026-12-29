"""No answers or scoring imported. Verify all identities, jobs, prices and same-history controls before opening."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,sys,math,csv,datetime
import inspect11
HERE=Path(__file__).resolve().parent
assert Path.cwd().resolve()==HERE and __debug__
def plain(p):
    a=Path(p).absolute()
    assert a.resolve(strict=True)==a and a.is_relative_to(HERE)
    return a
def H(p):return hashlib.sha256(plain(p).read_bytes()).hexdigest()
def rd(p):return json.loads(plain(p).read_bytes())
def write(dest,r):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    assert dest.parent.resolve()==dest.parent.absolute()and dest.absolute().is_relative_to(HERE)
    with dest.open('x',encoding='utf8')as f:json.dump(r,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def csvout(f,arr):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    assert f.absolute().is_relative_to(HERE) and f.parent.resolve()==f.parent.absolute()
    with f.open('x',encoding='utf-8-sig',newline='')as g:
        w=csv.DictWriter(g,fieldnames=list(dict.fromkeys(v for r in arr for v in r)));w.writeheader();w.writerows(arr)
raw=HERE.parents[1]/'R10/allow10.json'
assert raw.resolve(strict=True)==raw and hashlib.sha256(raw.read_bytes()).hexdigest()==rd('protocol.lock.json')['allow']
W=json.loads(raw.read_bytes())
assert len(W['dev'])==len({x['parent']for x in W['dev']})==len({x['src']for x in W['dev']})==48
FULL=rd('predictions.full.lock.json');LOCAL=rd('predictions.local.lock.json')
assert FULL['local']==H('predictions.local.lock.json') and FULL['layouts']==LOCAL['layouts']==H('layouts.lock.json')
assert FULL['protocol']==LOCAL['protocol']==H('protocol.r2.lock.json')
assert FULL['locked']>LOCAL['locked']
def plan(cell):return rd('layouts/'+cell+'/plan.json')
def info(job,j):return job+'/i%02d.json'%j
def pages(route,j):
    paths=[info(route[m],j)for m in ['bank','task','single']]
    b,t,s=map(rd,paths)
    w=W['dev'][j]
    for d in [b,t,s]:assert (d['j'],d['idx'],d['src'],d['qids'])==(j,w['i'],w['src'],w['qids'])
    for d in [t,s]:
        assert d['archive']==H(paths[0]) and d['history']==b['hashes'] and all(d[k]==b[k]for k in ['N','s','rope_delta'])
    assert set(t['entries'])==set(s['entries'])==set(b['archive'])
    return b,t,s
def check_trace(x,kind):
    assert len(x['kl'])==2 and all(math.isfinite(v)and v>=-1.e-8 for v in x['kl'])
    for i,key in enumerate(['first','own']):
        y=x[key];n=len(y['ids'])+int(y['eos']);assert 1<=n<=24 and (y['eos']or n==24)
        if kind=='mech':
            q=x['sequence'][key];seq=q['ids'];assert len(seq)==len(q['margins'])==n
        else:
            q=x['sequence'][i];seq=q['ids']
            assert n==len(seq)==q['length']==len(q['top'])
            for token,(best,second,margin)in zip(seq,q['top']):
                assert best!=second and math.isfinite(margin)and margin>=0 and (margin==0 or token==best)
        assert seq[:len(y['ids'])]==y['ids']
def equal(a,b):
    return all(a[v]==b[v]for v in ['first','own','hist','length','kl','sequence'])
def pairs(rec):
    for k,v in rec['uniform']['answers'].items():
        for mode,u in v.items():yield 'uniform',k,mode,u
    if 'intervention'in rec:
        for k,v in rec['intervention']['mech']['layouts'].items():
            for mode,u in v['answers'].items():
                yield 'mech',k,mode.replace('nshift','shift'),u
def panel_pairs(rec,section):
    for label in ['A150','A22']:
        for item,u in rec[label+'_'+section]['answers'].items():
            if item=='BF':yield section,label+'_BF','0',u
            else:yield section,*item.split('/'),u
def panel_verify(cell,source,pl,record,b,j):
    n=0
    for panel in ['A150','A22']:
        group=pl['panels'][panel];data=record[panel+'_'+source]
        arms=[k+'/'+r for k in [group['H']]+group['K']+group['V'] for r in pl['reads'][k]]
        assert set(data['answers'])=={'BF'}|set(arms)
        if source=='batch':
            assert data['batch']==10 and all(len(y)==10 and y[0]==y[-1]==y[-2]=='BF'for y in data['order'])
            assert arms==[v for y in data['order']for v in y if v!='BF']
        else:assert data['batch']==1 and data['mode']=='full'
        for k in group['V']+[group['H']]:assert equal(data['answers'][k+'/0'],data['answers'][k+'/C'])
    for a,k,r,u in panel_pairs(record,source):
        check_trace(u,a)
        assert u['hist'][0]==b['hashes'][0]
        n+=1
    return n

def job_proof(job,tag):
    meta=rd(job+'/env.json')
    assert meta['proof']==H('predictions.full.lock.json') and meta['tag']==tag
    assert float(meta['utc'])>=datetime.datetime.fromisoformat(FULL['locked']).timestamp()
    return meta
def compare_cross(route,extra):
    tag=extra['tag'];job=extra['job']
    assert job_proof(job,tag)['devices']!=job_proof(route['task'],tag)['devices']
    tests=[]
    for j in extra['j']:
        a=rd(info(route['task'],j));b=rd(info(job,j))
        assert all(a[k]==b[k]for k in ['src','qids','archive','history','j','N','s','rope_delta'])
        for cell,v in b['entries'].items():
            first=a['entries'][cell];cnt=dif=kl0=hashes=0
            for loc in ['uniform','A150_batch','A22_batch']:
                if loc not in v:continue
                if loc=='uniform':
                    it=lambda r:{(n,h):e for n,x in r['answers'].items()for h,e in x.items()}
                else:
                    assert v[loc]['order']==first[loc]['order']
                    it=lambda r:r['answers']
                left,right=it(v[loc]),it(first[loc])
                assert set(left)==set(right)
                for name,r in left.items():
                    s=right[name];cnt+=1
                    dif+=any(r[k]!=s[k]for k in ('first','own','hist','length','sequence'))
                    hashes+=int(r.get('sha')!=s.get('sha'))
                    kl0=max(kl0,*[abs(k-t)for k,t in zip(r['kl'],s['kl'])])
            tests.append(dict(tag=tag,j=j,cell=cell,job=job,compared=cnt,diff=dif,sha_diff=hashes,kl_max=kl0,sha=H(info(job,j))))
    return tests
def audit(route,log=None):
    proofs={};counts=defaultdict(Counter);prices={};pairs0=[];ctrl=[];mh=[];state={}
    for tag,k in route['tags'].items():
        for key in ['bank','task','single']:
            a=k[key];proofs[a]=dict(env=H(a+'/env.json'),device=job_proof(a,tag)['devices'],rows=[])
        dest=k['price']
        pri=rd(dest+'/summary.json')
        assert pri['bank']==k['bank'] and pri['files_sha']==H(dest+'/files.csv') and len(pri['pages'])==48
        prices[tag]={key:pri[key]for key in ('verified','physical','seconds')}
        for j in range(48):
            b,t,s=pages(k,j)
            assert pri['pages'][str(j)]['sha']==H(info(k['bank'],j))
            for key in ['bank','task','single']:
                proofs[k[key]]['rows'].append(H(info(k[key],j)))
            assert all(t['entries'][tag+'_rot']['match'].values())
            z=inspect11.verify(inspect11.row(t),W)
            for lay,m in z['layouts'].items():
                mh.append(dict(tag=tag,j=j,layout=lay,sham=m['sham'],local=m['local'],nohook=m['nohook'],
                    **m['same'],mixed10=m['mixed']['10'],mixed01=m['mixed']['01'],**m['maxima']))
            for cell,rec in t['entries'].items():
                pl=plan(cell);stats=counts[cell]
                if j==0:
                    q=rd('Sum'+cell+'/summary.json')
                    assert q['cell']==cell and not q['CAL_only']
                    for kf,doc in q['files'].items():assert H('Sum'+cell+'/'+kf)==doc['sha']
                stats['n']+=1
                a=b['archive'][cell];files=a['files']
                if j in (0,24):stats['independent_scalar_check']+=a['decode']['elements']
                for n,arm in files.items():
                    if n=='BF':continue
                    assert set(arm)==set(pl['reads'][n])
                    for g,r in arm.items():
                        if g not in ('IP','IP1'):assert r['sha']==arm['0']['sha']
                        assert r['bytes']==arm['0']['bytes']and r['layout']==pl['layouts'][n]
                for sec,lay,g,x in pairs(rec):
                    check_trace(x,sec);stats[sec]+=1
                    if sec=='uniform':assert x['hist'][0]==b['hashes'][0]
                u=rec['uniform']['answers']
                for n,v in u.items():
                    if n!='BF':assert set(v)==set(pl['reads'][n])|{'ZERO'}
                    same=equal(v['0'],v['ZERO'])
                    samehist=all(v['0'][key]==v['ZERO'][key]for key in ['first','own','hist','length'])
                    if 'C'in v and not pl['cert'][n]['global_K1']:
                        assert equal(v['ZERO'],v['C']) and v['ZERO']['sha']==v['C']['sha']
                    ctrl.append(dict(cell=cell,layout=n,j=j,sha_equal=v['0']['sha']==v['ZERO']['sha'],same_trace_and_kl=same,history=samehist))
                    if not samehist:stats['zero_history_difference']+=1
                    if not same:stats['zero_log_difference']+=1
                for obj,sec in [(rec,'batch'),(s['entries'][cell],'single')]:
                    stats[sec]+=panel_verify(cell,sec,pl,obj,b,j)
                    stats['peak']=max(stats['peak'],obj['peak'])
        print(tag,'archive and history checks',prices[tag],dict(counts[tag+'_rot']),flush=True)
    for r in route['overlap']:pairs0+=compare_cross(route['tags'][r['tag']],r)
    res=dict(jobs=proofs,counts=counts,prices=prices,cross=pairs0,full=H('predictions.full.lock.json'),routes=route)
    if log:
        csvout(Path(log)/'mechanism.csv',mh);csvout(Path(log)/'zero.csv',ctrl)
        csvout(Path(log)/'cross.csv',pairs0);write(Path(log)/'evidence.json',res)
    return res
if __name__=='__main__':audit(rd(sys.argv[1]),sys.argv[2])
