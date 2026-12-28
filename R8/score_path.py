"""Prespecified paired decomposition on the same history. Coordinates ordered along an explicit replacement path."""
from evaluate8 import *
def score(tag):
    name='Path'+tag;z=read(name);h=z['env'];v=h['prior']
    cal=read('Bank'+tag);talk=read('Talk'+tag)
    assert h['bank']==cal['attestation']['env']and h['qa']==talk['attestation']['env']and h['script']==digest(P/'trace8.py')
    assert h['protocol']==digest(P/'误差分解.md') and len(z['items'])==96
    old=pd.read_csv(R/('Talk'+tag+'_scores.csv')).set_index(['image','name'])
    s=v['sources']['global'][-1];prime=v['sources']['global'][:-1]
    indices=np.arange(v['n']);owner=np.asarray(v['owner'])
    targets={'all':np.ones(len(owner),dtype=bool),'shared':owner==s,'later':(owner==s)&(indices!=s),
      'writer':(indices==s),'private_global':np.isin(owner,prime),'local':~np.isin(owner,v['sources']['global'])}
    result=[];maxerror=0
    scores=h['metrics'];at=scores.index('total')
    for i,(r,b,a) in enumerate(zip(z['items'],cal['items'],talk['items'])):
        assert r['src']==b['src']==a['src']and r['qids']==b['qids']==a['qids']
        assert b['config']['cal'][s]==[b['N'],16,16]
        for turn,t in r['results'].items():
            X=np.array(t['values']);assert X.shape==(v['n'],3,len(scores))and np.isfinite(X).all()
            maxerror=max(maxerror,float(X[:,:,-2:].max()))
            assert X[owner==s,0,2:4].max()<1.e-8 and X[:,1:,1].max()<1.e-8
            assert np.allclose(X[owner==s,0,at],X[owner==s,0,scores.index('query')],atol=1.e-6,rtol=1e-4)
            for region,j in targets.items():
                for idx,k in enumerate(h['names'][1:]):
                    q=dict(tag=tag,index=i,image=r['src'],history=turn,region=region,name=k,
                           kl=t['kl'][idx+1],score=old.loc[(r['src'],k),turn])
                    q.update({key:val for key,val in zip(scores,X[j,idx,:].mean(0))})
                    result.append(q)
    assert maxerror<.002
    f=pd.DataFrame(result);f.to_csv(R/(name+'_scores.csv'),index=False)
    group=f.groupby(['index','region','name'])[['total','query','key','value','support','alpha','base','bound','lost','score','kl']].mean()
    records=[]
    for g in targets:
        y=group.xs(g,level='region')
        for k,u in y.groupby('name'):
            tab0=dict(tag=tag,region=g,name=k,max_check=maxerror,**u.mean().to_dict())
            records.append(tab0)
    pack=[]
    for region in ('shared','later','all','private_global'):
        x=group.xs(region,level='region')
        for a,b in [('cal','qcredit'),('qu33','qcredit')]:
            data=dict(tag=tag,region=region,left=a,right=b)
            for metric in ('query','total','kl'):
                D=x[metric].unstack();tab(data,metric,(D[a]-D[b]).values,4)
            pack.append(data)
    sub=f[(f.region=='shared')&(f.history=='fixed')];w=sub.pivot(index='index',columns='name',values='overlap')
    assert (w.max(axis=1)-w.min(axis=1)).abs().max()<1.e-6
    ov=w.cal.to_numpy();diff=y1=group.xs('shared',level='region').score.unstack();gain=(diff.qcredit-diff.cal).to_numpy()
    ids=np.argsort(ov)
    put(name+'_summary',dict(rows=records,pairs=pack,median_overlap=np.median(ov),gap_lower_half=gain[ids[:48]].mean(),gap_upper_half=gain[ids[48:]].mean()))
    print(tag,'max check',maxerror,'overlap',round(np.median(ov),3),'lower/upper halves',gain[ids[:48]].mean(),gain[ids[48:]].mean())
    print(pd.DataFrame(records).query("region=='shared'")[['tag','name','query','total','key','value','kl']].round(4).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[1:]:score(k)
    pool('Path','path')
    frames=[r for p in sorted(R.glob('Path?_summary.json'))for r in json.loads(p.read_bytes())['pairs']]
    pd.DataFrame(frames).to_csv(R/'path_pairs.csv',index=False)