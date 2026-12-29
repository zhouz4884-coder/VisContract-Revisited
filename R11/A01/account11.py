"""Read only the named R11 worker ledger; count a card once per elapsed second including startup, loading and I/O."""
from evidence11 import *
import statistics,os
TAGS='BENMQ'
jobs=dict(zip(TAGS,['TestB2','TestE','TestN','TestM','TestQ3']))
slots={'B':(75,24,96),'E':(55,24,70),'N':(55,24,70),'M':(78,24,124),'Q':(74,36,208)}
route=dict(tags={tag:dict(bank='Bank'+('B2'if tag=='B'else tag),task=jobs[tag],single='Single'+tag,price='Price'+('B2'if tag=='B'else tag))for tag in TAGS},
           overlap=[dict(tag=tag,job='Check'+tag,j=[0,24])for tag in 'BQ'])
def slices(j):
    rows=[];num={}
    for t in TAGS:
        u,m,b=slots[t]
        for label,job,count in [('archive',route['tags'][t]['bank'],0),('main',jobs[t],u+m+b),('single',route['tags'][t]['single'],b)]:
            n=j.get(job,{}).get('n',0)
            rows.append(dict(tag=t,stage=label,n=n,remaining_pages=48-n,logical_arms=n*count,remaining_arms=(48-n)*count))
            num[label]=num.get(label,0)+n
    return num,rows
def jsonl(name):return [json.loads(w)for w in plain(name).read_bytes().splitlines()if w.strip()]
def mk():
    ledger=jsonl('workers11.jsonl');usage=jsonl('usage11.jsonl')
    bef={e['job']:e for e in ledger if e['op']=='start'};end={e['job']:e for e in ledger if e['op']=='end'}
    assert bef.keys()==end.keys()and len(bef)*2==len(ledger)
    rows=[];cards=[0.,0.];prev=[0,0]
    for name,t in bef.items():
        a=end[name];i=t['card']
        assert t['at']>=prev[i] and a['at']>=t['at'];prev[i]=a['at']
        cards[i]+=a['elapsed']/3600
        peaks=[];span=[]
        for k in range(48):
            root=Path(name)/f'i{k:02d}.json'
            if not root.is_file():continue
            row=rd(root);peaks.append(row.get('peak',0))
            if 'sec'in row or 'seconds'in row:span.append(row.get('sec',row.get('seconds')))
        if name.startswith('Full'):
            for cell in FULL['cells']:
                if name=='Full'+cell[0]:
                    for k in range(12):
                        row=rd(Path(name)/cell/f'i{k:02d}.json')
                        peaks.append(row['peak']);span.append(row['sec'])
        assert t['cmd'][0]in t['code']
        match=H(t['cmd'][0])==t['code'][t['cmd'][0]]
        rows.append(dict(job=name,card=i,uuid=t['device'][0],lib=t['lib'],utc=t['utc'],finish=a['utc'],rc=a['rc'],seconds=a['elapsed'],
             complete_inputs=len(peaks),peak_allocated_bytes=max(peaks or [0]),measured_page_s=sum(span)/len(span)if span else '',median_s=statistics.median(span)if span else '',
             overhead_s=a['elapsed']-sum(span)if span else '',argv=json.dumps(t['cmd']),program_hash=t['code'][t['cmd'][0]],current_match=match))
    required=[a for r in route['tags'].values()for a in [r['bank'],r['task'],r['single']]]+['CheckB','CheckQ']
    assert all(end[n]['rc']==0 for n in required)
    assert all(bef[n]['utc']>FULL['locked']for n in required)
    for t in TAGS:
        group=route['tags'][t];assert len({bef[group[k]]['device'][0]for k in ['bank','task','single']})==1
    dest=Path("deployment");checkpoints=[]
    for threshold in [6,16,32,48]:
        mark=Path('mark'+str(threshold)+'.json')
        if not mark.exists():assert sum(cards)<threshold+.05;continue
        z=rd(mark);num,r=slices(z['jobs'])
        checkpoints.append(dict(check=threshold,utc=z['utc'],hours=z['total'],card0=z['card_h'][0],card1=z['card_h'][1],free=z['free'],failures=sum(x['status']not in ('live',0)for x in z['jobs'].values()),
           **num,arms=sum(q['logical_arms']for q in r),remaining=sum(q['remaining_arms']for q in r)))
    size=max(t['free']for t in usage)-min(t['free']for t in usage)
    peak=[max(int(t['gpu'].splitlines()[i].split(',')[1])for t in usage)for i in range(2)]
    csvout(dest/'jobs.csv',rows);csvout(dest/'checkpoints.csv',checkpoints)
    used=sum(q['seconds']for q in rows if q['rc']!=0)
    report=dict(cards=cards,total_h=sum(cards),elapsed_h=(max(e['at']for e in end.values())-min(t['at']for t in bef.values()))/3600,
        n_jobs=len(rows),failed_h=used/3600,failed=[q['job']for q in rows if q['rc']!=0],observations=len(usage),max_gpu_MiB=peak,
        storage_free_range=size,min_free=min(t['free']for t in usage),marks=checkpoints,logical=sum(48*(x+y+2*z)for x,y,z in slots.values()),
        physical_bytes=sum(rd(v['price']+'/summary.json')['physical']for v in route['tags'].values()),code_mismatch=[q['job']for q in rows if not q['current_match']])
    write(dest/'resources.json',report);print(report)
if __name__=='__main__':
    if sys.argv[1:]and sys.argv[1]=='route':write('deployment/route.json',route)
    else:mk()
