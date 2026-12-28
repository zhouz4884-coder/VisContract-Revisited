"""Score complete or partial replay for independent image queries. No images/answers in summary."""
import math,hashlib,sys,json,re,collections,itertools,csv,os
from pathlib import Path
import numpy as np
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def dist(x,y):
    d=list(range(len(y)+1))
    for i,a in enumerate(x):
        v=[i+1]
        for j,b in enumerate(y):v.append(min(v[j]+1,d[j+1]+1,d[j]+(a!=b)))
        d=v
    return d[-1]
def canonical(x):return ' '.join(x.casefold().strip().split())
def score(txt,ref):
    s=canonical(txt);a=[canonical(x) for x in ref]
    v=max(1-dist(s,x)/max(len(x),len(s),1) for x in a)
    return (v if v>.5 else 0),int(s in a)
def conf(v,ind):
    x=np.asarray(v,float);assert x.shape==(2*ind.shape[1],)
    m=x.reshape(-1,2).mean(-1)
    return [round(100*t,4) for t in [m.mean(),*np.quantile(m[ind].mean(1),(.025,.975))]]
def process(d,o,part):
    root=Path(os.getenv('DISK',Path(__file__).resolve().parents[2]))
    fp=root/'VLAtest/VisContract_P14_2/results/p166_docvqa_hash_grouped_inputs/calibration/docvqa_samples.jsonl'
    refs={r['sample_id']:r for r in map(json.loads,fp.read_text().splitlines())}
    env=read(d/'env.json');files=sorted(d.glob('i*.json'))
    assert files and (part or len(files)==env['args']['n'])
    im=[];controls=collections.Counter();rows=[];tabs=collections.defaultdict(list)
    for f in files:
        z=read(f);iid=z['iid'];assert iid not in im and z['im_sha']==refs[z['original']]['image_sha256']
        im.append(iid);assert len(z['rows'])==2
        for r in z['rows']:
            ref=refs[r['key']];assert ref['image_id']==iid and ref['sample_id']!=z['original']
            a=r['control']
            if a:
                controls.update(audited=1,matched=int(a['native_match']),repeat=int(a['repeat']),logits_equal=int(a['first_logits_equal']))
            for frac,entry in r['measurements'].items():
                assert entry['duplicate_equal'] and entry['duplicate_logits']
                controls.update(same_batch=1)
                if 'batch_shape_match' in entry:
                    v=list(entry['batch_shape_match'].values());controls.update(reshape=len(v),reshape_ok=sum(v))
                preds=dict(full=r['full'],**entry['preds']);out={}
                for n,p in preds.items():
                    score1,ex=score(p['text'],ref['answers'])
                    rec=dict(arm=n,anls=score1,exact=ex,first=p['ids'][0] if p['ids'] else -1,
                        length=len(p['ids']),eos=int(p['eos']),tok_sha=hashlib.sha256(str(p['ids']).encode()).hexdigest())
                    out[n]=rec;rows.append(dict(iid=iid,qid=r['key'],frac=frac,
                        N=z['n'],B=entry['B'],d=entry['d'],overlap=entry['intersection'],
                        coverage=entry['coverage'].get(n,''),**rec))
                tabs[frac].append((entry,out))
    report=dict(inputs={p.name:sha(p) for p in files},source=env['source'],env=env,scorer=sha(__file__),reference=sha(fp),n_images=len(im),
        controls=controls,complete=len(im)==env['args']['n'],arms={})
    for frac,xx in tabs.items():
        seed=np.random.default_rng(20261227);ind=seed.integers(len(im),size=(10000,len(im)))
        def means(x):return [float(min(x)),float(np.median(x)),float(max(x))]
        def vals(a,k):return np.array([z[a][k] for _,z in xx])
        arms=list(xx[0][1])
        r=dict(n=len(xx),N=means([e['N'] for e,_ in xx]),B=means([e['B'] for e,_ in xx]),
            d=means([e['d'] for e,_ in xx]),overlap=float(np.mean([e['intersection'] for e,_ in xx])),summary={},pair={})
        for n in arms:
            score1=vals(n,'anls');exact=vals(n,'exact')
            r['summary'][n]=dict(anls=round(score1.mean()*100,4),exact=int(exact.sum()),truncated=int((1-vals(n,'eos')).sum()),
                       same_full_first=int((vals(n,'first')==vals('full','first')).sum()),same_full_ids=int((vals(n,'tok_sha')==vals('full','tok_sha')).sum()))
        for n,baseline in itertools.permutations(arms,2):
            delta=vals(n,'anls')-vals(baseline,'anls')
            de=vals(n,'exact')-vals(baseline,'exact')
            changed_first=vals(n,'first')!=vals(baseline,'first')
            r['pair'][n+'-'+baseline]=dict(d=conf(delta,ind),counts=[int(sum(delta>0)),int(sum(delta<0))],
                em=conf(de,ind),em_counts=[int(sum(de>0)),int(sum(de<0))],
                em_fixes_first_diff=int(sum((de>0)&changed_first)),em_harm_first_diff=int(sum((de<0)&changed_first)),
                delta_first=conf(delta*changed_first,ind),first_changed=int(changed_first.sum()))
        report['arms'][frac]=r
        print(frac,len(im),'images', {k:round(x['anls'],1) for k,x in r['summary'].items()})
        print('deltas',[(x,r['pair'][x]['d']) for x in ('current-old','swap-old','swap_mean-old','current_mean-current','full-current','uniform-old')])
    print(controls)
    with open(o+'.json','x') as h:json.dump(report,h,ensure_ascii=False,indent=1);h.write('\n')
    with open(o+'_rows.csv','x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':process(Path(sys.argv[1]),sys.argv[2],'--partial' in sys.argv)
