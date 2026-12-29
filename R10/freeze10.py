"""CPU preflight. Select only specified, previously used DEV/CAL identities. No scoring."""
from pathlib import Path
import hashlib,json,datetime,sys,os,subprocess
D=Path(__file__).resolve().parent
def old(f):
    p=D.parent/f
    assert p.resolve(strict=True)==p and p.is_file()
    return p
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(f,u):
    with (D/f).open('x',encoding='utf8')as o:json.dump(u,o,ensure_ascii=False,indent=1)
def rd(f):return json.loads(old(f).read_bytes())
s=rd('R9/split.json');t=rd('R9/side_split.json');assert t['lock']==sha(old('R9/split.json'))
a=s['dev'];b=t['side'];assert len(a)==len(b)==24 and len(set(a+b))==48
dev=[];doc=rd('R8/Doc_dialog/dialog96.json')
for j,i in enumerate(b+a):
    x=(t if j<24 else s)['parents'][str(i)]
    q=doc[i];assert q['sha']==x['sha'] and q['index']==i
    ids=[o['id'] for o in q['qs']]
    if j<24:
        f=rd('R9/results/FactorB/i%04d.json'%j)
        assert f['index']==i and f['src']==x['sha']and f['qids']==ids
    else:assert ids==x['ids']
    dev.append(dict(j=j,i=i,parent=x['parent'],src=x['sha'],qids=ids,group='DEV2' if j<24 else 'DEV1'))
ring=rd('R5/Doc_ring/doc_ring96.json')[:12]
cal=[dict(i=i,parent=s['ring'][i],src=u['sha'],qid=u['qs'][0]['id'])for i,u in enumerate(ring)]
assert len({x['parent']for x in dev+cal})==len({x['src']for x in dev+cal})==60
spec={};checks=json.loads((D/'tests/historical.json').read_bytes())
for tag in 'BENM':
    r=rd('R8/results/Low'+tag+'.json')['env']
    C=s['calibration'][tag]
    for i,row in enumerate(r['fit']['cal']):
        assert all(row[k]==C[i][k] for k in ('src','qid','length','T'))
        assert all(row[k]==cal[i][k]for k in ('src','qid'))
    prior=r['prior']
    first=checks['historical_layouts'][tag]
    spec[tag]=dict(rule=prior,cal=C,joint=r['fit']['risks']['joint_rate'],two=r['fit']['layouts']['joint_rate'],initial={k:first[k]for k in ('1.25','1.5')},receipts=s['receipts'][tag])
    for rate,cap in [('1.25',int(first['1.25']['cap'])),('1.5',int(first['1.5']['cap']))]:
        assert first[rate]['F']==rd('R9/floors.json')[tag][str(cap)]['floor_k']
        assert first[rate]['J']==rd('R9/cal0.json')[tag][str(cap)]['joint_rate']
    folder='R9/results/'+('Partition9'if tag=='B'else 'Part'+tag)
    dif=[]
    for j in range(24):
        x=rd(folder+'/i%04d.json'%j);assert x['index']==b[j]and x['src']==dev[j]['src']
        y=x['answers']
        if any(y['joint'][k]!=y['end'][k]for k in ('first','own')):dif.append(j)
    spec[tag]['legacy_differences']=dif
    print(tag,dif)
assert a[:8]==s['qwen']
write('allow10.json',dict(dev=dev,cal=cal,spec=spec,overlap=s['qwen']))
R9='README.md stage1_gate.zh.md report.zh.md theory.zh.md 精度复核.md 下一阶段.md reproduce.zh.md partition_plan.zh.md mechanism_replay.zh.md floor9.py constant9.py core9.py partition9.py partition_more.py factor9.py split.json side_split.json floors.json cal0.json'.split()
R8='复核.md engine4.py batch8.py quant.py bits.py dialog_io.py low_archive.py low_plan.py archive.py visual.py position_plan.py Doc_dialog/score_dialog.py'.split()
sources=['R8/'+s for s in R8]+['R9/'+s for s in R9]+['R8/results/Low'+t+'.json'for t in 'BENM']
write('historical10.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),untracked_R9=True,sha={f:sha(old(f))for f in sources}))
