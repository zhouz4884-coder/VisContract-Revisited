"""Question-level records for equal-budget row allocation, and independent key geometry checks."""
import json,sys,math,numpy as np,pandas as pd,hashlib
from probe_summary import j,R,P,ci,sha
import row_controls as rc,row_solver,choose
from board import cij
sys.path[:0]=[str(P/'ChartQA_holdout'),str(P/'Doc_holdout')]
import score_fresh as chart,score_freshdoc as doc
def edge(name):
    v=j(name);env=v['env'];tag=name[4:]
    post=j('Post'+tag)
    assert post['env']['script']==env['post'] and len(v['items'])==len(post['items'])==107
    rows=[]
    for item,old in zip(v['items'],post['items']):
        assert old['src']==item['src'] and old['qid']==item['qid']
        rec=dict(qid=item['qid'],image=item['src'],task=item['set'])
        scores=np.array(item['m']);mean=scores.mean(0)
        check=np.array(old['m'])
        for a,b in [('plain','plain'),('ls3','ls3'),('count','minmax_count')]:
            i=env['estimators'].index(a);u=post['env']['estimators'].index(b)
            gap=np.abs(scores[:,i,0]-check[:,u,0]).max()
            assert gap<.001,(name,item['qid'],gap)
            rec[a+'_samegap']=gap
        assert np.max(np.abs(scores[:,:,0]-scores[:,:,1]-scores[:,:,2]))<.0001
        for i,k in enumerate(env['estimators']):
            for col,x in zip(env['metrics'],mean[i]):rec[k+'_'+col]=float(x)
        rec.update(dict(zip(env['other'],np.array(item['aux']).mean(0).tolist())))
        for k,w in [('plain','count'),('plain','naive'),('naive','protect'),('naive','count'),('ls3','restore'),('damage','plain'),('rotate','plain'),('damage','rotate')]:
            for metric in ('KL','readout'):rec[k+'-'+w+'_'+metric]=rec[k+'_'+metric]-rec[w+'_'+metric]
        rows.append(rec)
    f=pd.DataFrame(rows);f.to_csv(R/(name+'_metrics.csv'),index=False)
    assert f.qid.is_unique and f.image.is_unique
    allrows=[]
    for label,g in f.groupby('task'):
        r=dict(tag=tag,task=label,n=len(g))
        for col in list(g)[3:]:cij(r,col,ci(g[col].values))
        allrows.append(r)
        print(name,label,'singleton pct',round(100*r['fraction'],3),'attention-weighted pct',round(100*r['att_fraction'],3),*[round(r[m+'_KL'],4)for m in env['estimators']])
    (R/(name+'_summary.json')).write_text(json.dumps(dict(raw=sha(R/(name+'.json')),rows=allrows),indent=1)+'\n')
def row(name):
    tag=name[3:];v=j(name);env=v['env']
    old=j('Cal'+tag)['items'];rule=choose.choose(old)
    assert len(old)==12 and np.allclose(rc.coefficient(old),env['c'])
    assert env['solver']==sha(P/'row_solver.py') and env['row']==sha(P/'row_controls.py')
    assert env['calibration']==[x['image'] for x in old] and env['methods']==rc.METHODS
    prev=set(env['calibration'])|{x['image']for a in ['Task','Chart']for x in j(a+tag)['items']}
    for p in ('FilesL','FilesG'):prev.update(x['src'] for x in j(p)['items'])
    manifests={}
    for h,stem in [('doc','Doc_holdout/doc_fresh96'),('chart','ChartQA_holdout/chart_fresh192')]:
        manifests[h]=json.loads((P/(stem+'.json')).read_bytes())
    rows=[];meta=[];cached={}
    for e in v['items']:
        src=e['src'];key=e['qid'];task=e['set'];z=e['plan'];N=z['N']
        assert e['control'] and src not in prev and e['output']['duplicate']['ids']==e['output']['sqrt']['ids']
        item=manifests[task][e['index']]
        assert item['qs'][0]['id']==key
        if 'sha' in item:assert src==item['sha']
        rec=dict(qid=key,image=src,task=task,ordinal=e['index'],N=N,solve_ms=e['solve_ms'],subbatches=e['subbatches'])
        H=z['H'];D=z['D'];S=e['nonvisual'];L=env['L'];g=env['block']
        if (N,H,D) not in cached:cached[N,H,D]=rc.pick(rule,env['c'],env['mass'],N,H,D,row_solver.solve)
        assert z==cached[N,H,D]
        fixed=52+4*L+4*S*L*H*D
        raw=(N+S)*4*L*H*D
        rec['raw_bytes']=raw;rec['budget']=fixed+g*z['cap']
        for k in rc.METHODS[:-1]:
            u=e['output'][k];rec[k]=100*float((chart if task=='chart'else doc).score_id(key,u['text']))
            rec['kl_'+k]=u['kl'];rec['len_'+k]=len(u['ids']);rec['trunc_'+k]=int(not u['eos'])
            rec['bytes_'+k]=raw if k=='bf' else fixed+g*z['cost'][k]
            if k not in ('bf','high'):assert rec['bytes_'+k]<=rec['budget']
        rows.append(rec)
    f=pd.DataFrame(rows);assert f.qid.is_unique and f.image.is_unique
    assert f.groupby('task').size().to_dict()=={'doc':96,'chart':192}
    f.to_csv(R/(name+'_scores.csv'),index=False);allrows=[]
    def summarize(label,g):
        d=dict(tag=tag,task=label,n=len(g),solve_ms=float(g.solve_ms.median()),bf_bytes=int(g.raw_bytes.sum()),budget=int(g.budget.sum()))
        for k in rc.METHODS[:-1]:
            d[k]=float(g[k].mean());d['kl_'+k]=float(g['kl_'+k].mean())
            d['trunc_'+k]=int(g['trunc_'+k].sum());d['pct_'+k]=float(100*g['bytes_'+k].sum()/g.raw_bytes.sum())
        for k,r in [('sqrt',b)for b in ['uniform','flat','linear','mass','prefix','direct','single','att_binary','weighted','shared','sqrt_ring','high','bf']]+[('shared','flat'),('sqrt_ring','uniform_ring'),('uniform_ring','uniform'),('flat','uniform'),('direct','prefix')]:
            for pre in ('','kl_'):
                vals=(g[pre+k]-g[pre+r]).values
                cij(d,pre+k+'-'+r,ci(vals))
        print(name,label,'pct',round(d['pct_sqrt'],3),'scores',*[round(d[k],2)for k in rc.METHODS[:-1]])
        allrows.append(d)
    for label,g in f.groupby('task'):
        summarize(label,g)
        if label=='chart':
            for t,side in enumerate(['human','generated']):summarize(side,g[g.ordinal%2==t])
    (R/(name+'_summary.json')).write_text(json.dumps(dict(raw=sha(R/(name+'.json')),rows=allrows),indent=1)+'\n')
def pool():
    for name in ('Edge','Row'):
        a=[]
        for f in sorted(R.glob(name+'?_summary.json')):a+=json.loads(f.read_bytes())['rows']
        if a:pd.DataFrame(a).to_csv(R/(name.lower()+'.csv'),index=False)
if __name__=='__main__':
    for n in sys.argv[1:]:
        if n.startswith('Edge'):edge(n)
        elif n.startswith('Row'):row(n)
        else:raise ValueError(n)
    pool()