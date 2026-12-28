"""Analyze the predeclared low-bit contrasts on reserve images, never on the first dialog bank."""
from evaluate8 import *
import low_plan as lp
from score_reserve import score_id
def score(k):
    x=read('Low'+k);assert len(x['items'])==96
    h=x['env'];v=h['prior'];fit=h['fit'];prices=v['price'];w=len(prices);prior=ref(k)
    assert digest(P/'reserve_lock.json')=='6f3f3e477b603c4a2e3e213ba33d0b07465a36fa0c084fdd151aa77fda2e9650'
    for f,s in json.loads((P/'reserve_lock.json').read_bytes()).items():assert digest(P/f)==s
    assert h['script']==digest(P/'low8.py') and prior['attestation']['env']==fit['origin']
    for n,z in h['deps'].items():assert digest(P/('Doc_dialog'if n.startswith('reserve')else '')/n)==z
    plans,risk=lp.score(v,prior['env'],fit['cal'])
    assert plans==fit['layouts']
    for a in risk:assert np.allclose(risk[a],fit['risks'][a],rtol=1e-7)
    docs=json.loads((P/'Doc_dialog'/'reserve96.json').read_bytes())
    omit={q['sha'] for q in json.loads((P/'Doc_dialog'/'dialog96.json').read_bytes())}|{p['src']for p in fit['cal']}
    output=[];assess=[];layout=[]
    for name,arr in plans.items():
        assert 4*sum(prices)==sum((a+b)*s for (a,b),s in zip(arr,prices))
        for i,(xk,xv)in enumerate(arr):
            layout.append(dict(tag=k,method=name,owner=i,readers=v['owner'].count(i),global_layer=int(i in v['sources']['global']),k=xk,v=xv))
    for j,(q,y)in enumerate(zip(x['items'],docs)):
        assert q['index']==j and q['src']==y['sha']and q['qids']==[u['id']for u in y['qs']]and q['src']not in omit
        a,b=q['qids'];n,s=q['N'],q['s'];fee=n*sum(prices)//8+sum(prices)+4*n*v['heads']*w
        header=4*(8+v['n']+5*w);dense=(n+s)*sum(prices)
        assert sorted(q['order'])==list(range(n)) and q['duplicate']and q['answers']['fisher']==q['answers']['repeat']
        assert len(q['storage'])==len(plans)+3
        for name,c in q['storage'].items():
            if name in plans:assert c['charge']==fee
            elif name=='full':assert c['charge']==n*sum(prices)
            else:assert c['charge']==np.dot(q['rows'][name],prices)<=fee<c['charge']+min(prices)
            assert c['bytes']==header+s*sum(prices)+c['charge']
            r=q['answers'][name];assert n+s+r['suffix']+24<v['window']
            first=100*score_id(a,r['first']['text']);own=100*score_id(b,r['own']['text'])
            output.append(dict(tag=k,index=j,image=q['src'],name=name,first=first,own=own,u=min(first,own),both=100*int(first==own==100),
                  firstkl=q['firstkl'][name],dense=dense,total=c['bytes'],vision=n*sum(prices),charge=c['charge'],
                  cut=int(not r['first']['eos']or not r['own']['eos'])))
        if not j%12:
            for name,obs in {**q['solo'],'native':q['native']}.items():
                p=q['answers']['full' if name=='native'else name]
                for i,u in enumerate(obs):assess.append(dict(tag=k,index=j,turn=i,method=name,same=int(u==p[['first','own'][i]]),
                    difference=100*(score_id([a,b][i],u['text'])-score_id([a,b][i],p[['first','own'][i]]['text']))))
    t=pd.DataFrame(output);assert len(t)==96*13 and len(assess)==96
    for n,f in [('scores',t),('choices',pd.DataFrame(layout)),('check',pd.DataFrame(assess))]:
        f.to_csv(R/('Low'+k+'_'+n+'.csv'),index=False)
    print(k,t.groupby('name')[['u','both','firstkl']].mean().round(3).to_string())
def combine():
    by={}
    for f in ['scores','choices','check']:
        by[f]=pd.concat([pd.read_csv(R/('Low'+k+'_'+f+'.csv'))for k in 'NMBE'])
        by[f].to_csv(R/('low_'+f+'.csv'),index=False)
    a=by['scores'];assert a.groupby('image').size().eq(4*13).all()
    t=a.groupby(['tag','name'])[['first','own','u','both','firstkl','cut','dense','total','vision','charge']].mean()
    t['pct']=100*t.total/t.dense;t['img_pct']=100*t.charge/t.vision
    t.to_csv(R/'low_models.csv')
    panel=a.groupby(['index','name'])[['first','own','u','both','firstkl','cut']].mean().reset_index()
    panel.groupby('name').mean().to_csv(R/'low_panel.csv')
    rec=[]
    for tag,g in [('all',panel)]+list(a.groupby('tag')):
        for metric in ['u','both','own','firstkl']:
            d=g.pivot(index='index',columns='name',values=metric)
            for x,y in [('fisher',k)for k in d if k!='fisher']+[('content','u22'),('response','content'),('u22','cal'),('joint_rate','u22'),('separate','writer')]:
                gap=(d[x]-d[y]).values
                adjust=(3 if tag=='all' else 12)if metric=='u'and x=='fisher'and y in ['u22','separate','joint_rate']else 1
                r=dict(tag=tag,a=x,b=y,metric=metric,wins=int((gap>0).sum()),losses=int((gap<0).sum()),adjust=adjust)
                tab(r,'diff',gap,adjust);rec.append(r)
    q=pd.DataFrame(rec);q.to_csv(R/'low_intervals.csv',index=False)
    print(q[(q.tag=='all')&(q.metric=='u')][['a','b','diff','diff_family_lo','diff_family_hi']].round(3).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[1:]:score(k)
    if all((R/('Low'+k+'_scores.csv')).exists()for k in 'NMBE'):combine()