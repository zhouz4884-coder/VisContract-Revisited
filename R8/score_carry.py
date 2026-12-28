"""Post-hoc transfer across rate costs. Never fold these arms into original hypothesis testing."""
from evaluate8 import *
import reuse_plan as rp
from score_reserve import score_id
def score(tag):
    name='Carry'+tag;z=read(name);e=z['env'];v=e['prior'];source=ref(tag);low=read('Low'+tag)
    assert e['script']==digest(P/'reuse8.py')and e['planner']==digest(P/'reuse_plan.py')and e['protocol']==digest(P/'迁移反证.md')
    assert e['low']==low['attestation']['env']and e['origin']==source['attestation']['env']
    plans=rp.allocation(source['env']);plans['norm']=rp.normalized(v,low['env']['fit']['cal']);plans['fisher']=low['env']['fit']['layouts']['fisher']
    assert plans==e['plans']
    for k,arr in plans.items():assert sum(sum(q)*b for q,b in zip(arr,v['price']))==4*sum(v['price'])
    rows=[]
    for i,(q,y) in enumerate(zip(z['items'],low['items'])):
        assert (q['qids'],q['src'],q['N'],q['s'])==(y['qids'],y['src'],y['N'],y['s'])
        assert q['answers']['dup']==q['answers']['joint']
        for k in plans:
            x=q['answers'][k];first,second=q['qids']
            a=100*score_id(first,x['first']['text']);b=100*score_id(second,x['own']['text'])
            d=dict(tag=tag,index=i,image=q['src'],name=k,first=a,own=b,u=min(a,b),both=int(a==b==100)*100,
                tail=sum(plans[k][-1]),keybits=plans[k][-1][0],valuebits=plans[k][-1][1])
            if k in ('joint','uniform','fisher'):
                orig=y['answers'][{'uniform':'u22','joint':'joint_rate','fisher':'fisher'}[k]]
                d['same']=int(all(x[j]==orig[j]for j in ('first','own')))
                d['delta']=d['u']-min(100*score_id(first,orig['first']['text']),100*score_id(second,orig['own']['text']))
            rows.append(d)
    f=pd.DataFrame(rows);assert f.image.nunique()==96 and len(f)==96*len(plans)
    f.to_csv(R/(name+'_scores.csv'),index=False)
    print(tag,f.groupby('name').u.mean().round(2).to_dict())
def combine():
    f=pd.concat([pd.read_csv(R/('Carry'+k+'_scores.csv'))for k in 'NMBE']);assert f.image.nunique()==96
    cols=['first','own','u','both','tail','keybits','valuebits','same','delta']
    f.groupby(['tag','name'])[cols].mean().to_csv(R/'carry_models.csv')
    joint=f.groupby(['image','name'])[cols].mean().reset_index()
    joint.groupby('name')[cols].mean().to_csv(R/'carry_panel.csv')
    contrasts=[]
    for tag,t in [('all',joint)]+list(f.groupby('tag')):
        w=t.pivot(index='image',columns='name',values='u')
        for a,b in [('joint','read'),('joint','writer'),('read','writer'),('joint','uniform'),('joint','structure'),
          ('joint','mass'),('joint','count'),('joint','shuffle'),('joint_K','joint'),('read_K','read'),('joint','norm'),('norm','fisher')]:
            d=dict(tag=tag,a=a,b=b);tab(d,'diff',(w[a]-w[b]).values,12 if tag=='all'else 4);contrasts.append(d)
    x=pd.DataFrame(contrasts);x.to_csv(R/'carry_intervals.csv',index=False)
    print(x.query("tag=='all'")[['a','b','diff','diff_family_lo','diff_family_hi']].round(2).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[1:]:score(k)
    if all((R/('Carry'+k+'_scores.csv')).is_file()for k in 'NMBE'):combine()