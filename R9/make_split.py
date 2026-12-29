"""Determine development and control pages using identities alone. No answer fields used for selection."""
from pathlib import Path
import json,hashlib,itertools,sys,subprocess,platform
from collections import Counter
P=Path(__file__).resolve().parent;V=P.parent;R=V/'R8';U=R/'results'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def H(s):return hashlib.sha256(s.encode()).hexdigest()
def save(p,x):
    with Path(p).open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,indent=1)
def run():
    import pyarrow.parquet as pq
    from pathlib import Path
    hist=pq.ParquetFile(next((V/'R5/Doc_holdout').glob('*.parquet'))).read(columns=['ucsf_document_id','questionId']).to_pylist()
    parent={str(r['questionId']):H(r['ucsf_document_id'])for r in hist}
    doc=read(R/'Doc_dialog/selection.lock')['main']['dialog96'];raw=read(R/'Doc_dialog/dialog96.json')
    ring=read(V/'R5/Doc_ring/doc_ring96.json')[:12]
    for i,v in enumerate(ring):
        v['parent']=parent[v['qs'][0]['id'].split(':')[-1]]
    for i,r in enumerate(doc):
        assert raw[i]['sha']==r['sha'] and r['index']==i
    assert len(doc)==96 and len({r['parent']for r in doc+ring})==108 and len({r['sha']for r in doc+ring})==108
    seed='VisContract-R9/v2/by-parent/20261228/'
    order=sorted(range(len(doc)),key=lambda j:H(seed+doc[j]['parent']))
    parts=dict(smoke=order[24:28],dev=order[:24],qwen=order[:8],stress=order[:4],cal=list(range(12)))
    source={};meta={}
    for k in 'BNEM':
        rec=read(U/f'Low{k}.json')['env']
        source[k]=[dict(src=t['src'],qid=t['qid'],T=t['T'],length=t['length'])for t in rec['fit']['cal']]
        assert all(t['src']==d['sha'] and t['qid']==d['qs'][0]['id']for t,d in zip(source[k],ring))
        meta[k]=dict(dev=read(U/f'Dev{k}.json')['attestation']['env'],bank=read(U/f'Bank{k}.json')['attestation']['env'],talk=read(U/f'Talk{k}.json')['attestation']['env'])
    parents={str(i):dict(parent=doc[i]['parent'],sha=doc[i]['sha'],ids=[q['id']for q in raw[i]['qs']])for i in order[:28]}
    inputs={'dialog96.'+s:sha(R/('Doc_dialog/dialog96.'+s))for s in ('json','zip')}
    inputs.update({'../R5/doc_ring96.'+s:sha(V/('R5/Doc_ring/doc_ring96.'+s))for s in ('json','zip')})
    save(P/'split.json',dict(**parts,seed=seed,parents=parents,ring=[r['parent']for r in ring],calibration=source,inputs=inputs,receipts=meta))
    original=read(P/'plans/calibration_plans.json')
    assert original==read(P/'prior_kit/calibration_plans.json') and read(P/'plans/decision.json')==read(P/'prior_kit/decision.json')
    controls={}
    for k in 'BNEM':
        spec=original[k];w=spec['weight'];r=read(V/'R6/results'/('Price'+('Fix'if k=='B'else '')+k+'.json'))['env']
        curves=read(U/f'Low{k}.json')['env']['fit']['risks'];actions=list(itertools.product(range(1,6),repeat=2))
        def dp(risk,cap):
            t={0:(0.,())}
            for i,c in enumerate(w):
                after={}
                for j,u in enumerate(actions):
                    for b,(cost,prev) in t.items():
                        new=b+c*sum(u)
                        if new<=cap:after[new]=min(after.get(new,(float('inf'),())),(cost+risk[i][j],prev+(u,)))
                t=after
            return list(t[cap][1])
        controls[k]={}
        for cap in sorted(set([int(b*2*sum(w))for b in (1.25,1.5,2)]+([50,58]if k=='B'else []))):
            data={n:dp(curves[n],cap)for n in ['joint_rate','response','content','fisher']}
            for name in ['read','writer']:
                data[name]=dp([[v*(4.**-i+4.**-j)for i,j in actions]for v in r['policy']['measures'][name]],cap)
            controls[k][cap]=data
            if cap in [int(b*2*sum(w))for b in (1.25,1.5,2)]:
                v0=spec['budget'][str(cap/(2*sum(w)))]['pairs']['joint_rate']
                assert list(map(list,data['joint_rate']))==v0
    save(P/'cal0.json',controls)
    print(parts,sha(P/'split.json'),sha(P/'cal0.json'))
if __name__=='__main__':run()