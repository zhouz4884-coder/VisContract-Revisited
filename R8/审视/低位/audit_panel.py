"""End-to-end local-only R8 Low recalc. Reads frozen model output and original Parquet; no external I/O."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np, math, json, hashlib,csv,functools
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_low import loader,ROOT,HERE,sha
def H(x):return hashlib.sha256(x.encode("utf8")).hexdigest()
def read(p):return json.loads(p.read_bytes())
src=ROOT.parent/'R7'/'Doc_new'/'train-00003-of-00012.parquet'
assert sha(src)=='9f05b9bb30aa9467178d7505757cd7582d07cb44d421e31556f8d27334642e42'
doc=ROOT/'Doc_dialog'
assert sha(doc/'reserve.lock')=='f679549f2f816d0da4772e985f0c3ef312cd4efbe394ba73e53d0a1d4597b081'
assert sha(ROOT/'reserve_lock.json')=='6f3f3e477b603c4a2e3e213ba33d0b07465a36fa0c084fdd151aa77fda2e9650'
assert all(sha(ROOT/k)==v for k,v in read(ROOT/'reserve_lock.json').items())
meta=read(doc/'reserve.lock')['candidates']
items=read(doc/'reserve96.json')
assert len({r['parent'] for r in meta})==len({r['sha']for r in items})==96
src_rows=pq.read_table(src,columns=['questionId','question','answers','ucsf_document_id','docId']).to_pylist()
assert len(src_rows)==3289
labels={}
for i,(x,y) in enumerate(zip(meta,items,strict=True)):
    assert i==x['index']==y['index'] and x['sha']==y['sha'] and len(y['qs'])==2
    for j,q in enumerate(y['qs']):
        z=src_rows[x['rows'][j]]
        assert H(z['ucsf_document_id'])==x['parent'] and x['docId']==z['docId']
        assert q['id']=='r8reserve:'+str(z['questionId']) and q['q']==z['question']
        labels[q['id']]=z['answers']
assert len(labels)==192
def norm(x):return ' '.join(x.casefold().split())
@functools.lru_cache(None)
def similarity(x,y):
    if x==y:return 1.
    m,n=len(x),len(y)
    if abs(m-n)*2>=max(m,n):return 0.
    row=list(range(n+1))
    for i,u in enumerate(x,1):
        new=[i]
        for j,v in enumerate(y,1):new.append(min(new[-1]+1,row[j]+1,row[j-1]+(u!=v)))
        row=new
    d=row[-1]
    return 1.-d/max(m,n)if 2*d<max(m,n)else 0.
def score(key,pred):return 100*max(similarity(norm(pred),norm(y))for y in labels[key])
def one(x,qs):
    a,b=[score(q['id'],u['text'])for u,q in zip(x,qs)]
    return np.array([a,b,min(a,b),100.*(a==b==100),float(not all(z['eos']for z in x))])
METRICS=['first','own','u','both','truncated']
TAGS='NMBE'
def tab(z):return dict(zip(METRICS,z.mean((0,1)).tolist()))
def summaries(nrows=96):
    dct={};cost={};checks=[]
    seen=set()
    for a,tag in enumerate(TAGS):
        d,r=loader(tag)
        used=read(HERE/f'low_{tag}_review.json')
        assert used['sha']==sha(ROOT/'results'/('Low'+tag+'.json'))
        assert not any(used['gap'].values())
        csv_src=list(csv.DictReader((ROOT/'results'/f'Low{tag}_scores.csv').open(encoding='utf8')))
        lookup={(int(row['index']),row['name']):row for row in csv_src}
        assert len(lookup)==1248
        model=d['env']['prior']
        L,S,H=model['n'],len(model['price']),model['heads']
        price=np.array(model['price'])
        cash=[]
        plans=d['env']['fit']['layouts']
        assert len(plans)==10
        incl=4*(8+L+5*S)
        for i,page in enumerate(d['items']):
            assert page['index']==i and page['src']==items[i]['sha']
            qs=items[i]['qs']
            assert page['qids']==[q['id']for q in qs]
            assert page['duplicate'] and page['answers']['repeat']==page['answers']['fisher']
            nn,s=page['N'],page['s']
            dense=(nn+s)*price.sum()
            common=s*price.sum()+incl
            quant=nn*price.sum()//8+price.sum()+4*H*nn*S
            for key,record in page['storage'].items():
                one_pair=page['answers'][key]
                vs=one([one_pair['first'],one_pair['own']],qs)
                z=dct.setdefault(key,np.zeros((4,96,5)))
                z[a,i]=vs
                assert nn+s+one_pair['suffix']+24<model['window']
                if key=='full':charge=nn*sum(price)
                elif key in plans:
                    pl=np.array(plans[key])
                    assert np.all((pl>=1)&(pl<=5)) and int(price@pl.sum(1))==4*sum(price)
                    charge=quant
                else:
                    charge=price@page['rows'][key]
                    assert 0<=quant-charge<min(price)
                assert record['charge']==charge and record['bytes']==common+charge
                row=lookup[i,key]
                assert row['image']==page['src']
                np.testing.assert_allclose(vs,[float(row[k])for k in METRICS[:-1]+['cut']],atol=1.e-10)
                seen.add((tag,i,key))
            cash.append([dense,nn*sum(price),common+quant,quant,quant-page['storage']['cal']['charge'],quant-page['storage']['global_weight']['charge']])
            if page['native'] is not None:
                assert i%12==0
                for k,obs in {**page['solo'],'native':page['native']}.items():
                    key=k if k!='native' else 'full'
                    original=page['answers'][key]
                    base=[original['first'],original['own']]
                    sc=one(obs,qs)
                    delta=sc-dct[key][a,i]
                    checks.append(dict(i=i,tag=tag,k=k,baseline=dct[key][a,i].tolist(),solo=sc.tolist(),diff=delta.tolist(),same=[u==v for u,v in zip(obs,base)]))
        coins=np.array(cash)
        cost[tag]=dict(quant_size_range=[int(min(coins[:,2])),int(max(coins[:,2]))],
              total_pct=float(100*coins[:,2].sum()/coins[:,0].sum()),
              visual_pct=float(100*coins[:,3].sum()/coins[:,1].sum()),
              row_slack_max=coins[:,4:].max(0).astype(int).tolist(),row_slack_mean=coins[:,4:].mean(0).tolist())
    assert len(seen)==4*13*96 and len(checks)==4*8*6
    return dct,cost,checks
@functools.lru_cache(None)
def resamples(n):
    return np.random.default_rng(6122811).integers(n,size=(50000,n))
def gap(x,y,adjust=3):
    d=(x-y).mean(0)
    u=d[resamples(len(d))].mean(1)
    lo,hi,l,h=np.quantile(u,[.025,.975,.025/adjust,1-.025/adjust])
    return dict(diff=float(d.mean()),lo=float(lo),hi=float(hi),corrected_lo=float(l),corrected_hi=float(h),
                wins=int((d>1.e-9).sum()),losses=int((d< -1.e-9).sum()),ties=int((abs(d)<=1.e-9).sum()))
def compare(data,key,reference,metric='u',adjust=3,subset=None):
    col=METRICS.index(metric)
    x=data[key][:,:,col];y=data[reference][:,:,col]
    if subset is not None:x=x[:,subset];y=y[:,subset]
    return gap(x,y,adjust)
def run():
    data,cost,checks=summaries()
    modified={k:v.copy()for k,v in data.items()}
    mismatches=[]
    for r in checks:
        if not all(r['same']):mismatches.append(r)
        key=r['k'] if r['k']!='native'else 'full'
        if r['k']!='native':modified[key][TAGS.index(r['tag']),r['i']]=r['solo']
    results=dict(means={k:tab(z)for k,z in data.items()},by_tag={t:{k:tab(z[a:a+1])for k,z in data.items()}for a,t in enumerate(TAGS)},
                 cost=cost,mismatches=mismatches,nchecks=len(checks),original={},sensitivity={})
    table=list(csv.DictReader((ROOT/'results'/'low_intervals.csv').open(encoding='utf8')))
    for x,y in [('fisher',m)for m in data if m!='fisher']+[(m,'u22')for m in ('separate','joint_rate','response','geometry','writer')]+[('u22','cal'),('u22','global_weight'),('joint_rate','cal'),('u31','u13'),('response','joint_rate')]:
        ismain=x=='fisher' and y in ['u22','separate','joint_rate']
        key=x+'-'+y
        adj=3 if ismain else 1
        rec={m:compare(data,x,y,m,adj if m=='u' else 1) for m in METRICS[:-1]}
        if ismain:
            candidates=[row for row in table if row['tag']=='all'and row['a']==x and row['b']==y and row['metric']=='u']
            assert len(candidates)==1
            row=candidates[0]
            np.testing.assert_allclose([float(row[f])for f in ['diff','diff_family_lo','diff_family_hi']],[rec['u'][f]for f in ['diff','corrected_lo','corrected_hi']],atol=1e-9,rtol=1e-9)
            assert [int(row[f])for f in ['wins','losses']]==[rec['u'][f] for f in ['wins','losses']]
            mask=np.array([a%12!=0 for a in range(96)])
            changed=np.array([a not in set(t['i'] for t in mismatches)for a in range(96)])
            results['sensitivity'][key]=dict(only_observed_solo=compare(modified,x,y),
                    omit_all_checked=compare(data,x,y,subset=mask),
                    omit_known_mismatch_pages=compare(data,x,y,subset=changed),
                    simple_worst_single_cell_bound=100/384)
        results['original'][key]=rec
    target=HERE/'all_low_report.json'
    target.write_text(json.dumps(results,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf-8')
    print('Verified', len(labels),'objectives,',len(data)*4*96*2,'ANLS values',len(checks)*2,'probe turns')
    print(cost)
    print(mismatches)
    for k in ['full','fisher','u22','joint_rate','separate','response','cal','global_weight','geometry','u31','u13']:
        print(k,{j:round(v,5)for j,v in results['means'][k].items()})
    for k in ['fisher-u22','fisher-separate','fisher-joint_rate','fisher-response','fisher-writer','u22-cal','u22-global_weight','joint_rate-u22','response-joint_rate','u31-u13']:
        d=results['original'][k]
        print(k, [(x,round(d[x]['diff'],4),round(d[x]['corrected_lo'],4),round(d[x]['corrected_hi'],4))for x in ['u','first','own','both']],d['u']['wins'],d['u']['losses'],d['u']['ties'])
    print('sensitivity',results['sensitivity'])
if __name__=='__main__':run()

