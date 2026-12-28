"""Image-clustered contrasts over four equally sized, equally priced patterns. Model set is fixed."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd
import rules,choose
from board import fullnames,order
from probe_summary import j,R,ci,sha
def sample(x):
    y=ci(x);z=.025/4
    ar=x[np.random.default_rng(51375).integers(len(x),size=(50000,len(x)))].mean(1)
    return y+[float(u)for u in np.quantile(ar,[z,1-z])]
def rec(d,k,s):
    for ext,u in zip(('','_lo','_hi','_simlo','_simhi'),sample(s)):d[k+ext]=u
def check(tag):
    cfg=rules.allocation(choose.choose(j('Cal'+tag)['items']));m=cfg['policies'];n=cfg['n']
    u=np.array([[int(i in m[k])for i in range(n)]for k in ['hazard','exchange','shift1','shift2']])
    assert np.all(u.sum(1)==cfg['k']) and np.array_equal(u[0]+u[1],u[2]+u[3])
    assert len({tuple(v)for v in u})==4
    frames=[]
    for job in ('Task','Chart'):
        r=job+tag;raw=j(r);assert raw['env']['schedule']==cfg
        assert sha(R/(r+'.json'))==j(r+'_summary')['sha']
        d=pd.read_csv(R/(r+'_scores.csv'),dtype={'qid':str});assert d.qid.tolist()==[c['qid']for c in raw['items']]
        ids=[rules.code(m[x])for x in ('hazard','exchange','shift1','shift2')]
        for c in raw['items']:
            for (name_i,bits_i) in rules.plan(raw['env']['rules']):
                if not name_i in m:continue
                for (name_j,bits_j) in rules.plan(raw['env']['rules']):
                    if name_j in m and bits_i==bits_j:assert c['output'][name_i]==c['output'][name_j]
        d['mixed']=(d.shift1+d.shift2)/2.
        d['ends']=(d.exchange+d.hazard)/2.
        assert np.allclose(2*(d['mixed']-d['ends']),d.budget_interaction)
        d['budget_KL']=d.kl_hazard+d.kl_exchange-d.kl_shift1-d.kl_shift2
        d['both_gain']=d[['shift1','shift2']].max(axis=1)-d[['hazard','exchange']].max(axis=1)
        d['vs_exchange']=d.mixed-d.exchange
        d['selection']=d.weighted-d.direct
        d['bridge']=d.lastAB-d.weakAB
        d['both_worse']=((d.weakAB<d.weakA-1e-8)&(d.weakAB<d.weakB-1e-8)).astype(int)
        d['tag']=tag
        frames.append(d)
    f=pd.concat(frames,ignore_index=True)
    assert f.qid.is_unique and not set(f.image).intersection({v['image']for v in j('Cal'+tag)['items']})
    return f
def main():
    data=pd.concat([check(t)for t in order],ignore_index=True)
    assert len(data)==7*(219+128)
    measure=['budget_interaction','budget_KL','pred_interaction','selection','bridge','vs_exchange','both_worse','pred_strict_ids']
    for k in measure:
        if k!='budget_KL':data[k]*=100
    count=data.groupby(['dataset','qid','image']).size()
    assert count.eq(7).all()
    rows=[]
    for name,sub in data.groupby('dataset'):
        assert sub.groupby(['image','tag']).size().nunique()==1
        frame=sub.groupby(['image','tag'])[measure].mean()
        # Stratify the fixed panel, NOT statistical inference over unseen model draws.
        for t,w in [*[(tag,{tag:1}) for tag in order],
                   ('causal',{tag:1/6 for tag in 'Q3ILHG'}),
                   ('lineage',{'Q':.1,'I':.1,'3':.2,'L':.2,'H':.2,'G':.2}),
                   ('independent',{'L':1/3,'H':1/3,'G':1/3})]:
            tab=sum(weight*frame.xs(tag,level='tag') for tag,weight in w.items())
            assert not tab.isna().any().any()
            d=dict(tag=t,task=name,images=len(tab),nq=sub.qid.nunique())
            for k in measure:rec(d,k,tab[k].values)
            c=d['budget_interaction']
            d['exact_minimax4']=abs(c)/4
            d['minimax4_lower']=max(0,d['budget_interaction_simlo'],-d['budget_interaction_simhi'])/4
            rows.append(d)
    data[['qid','image','tag','dataset']+measure].to_csv(R/'same_price_examples.csv',index=False)
    table=pd.DataFrame(rows);table.to_csv(R/'same_price.csv',index=False)
    view=table[table.tag.isin(['causal','lineage','independent'])]
    print(view[['tag','task','budget_interaction','budget_interaction_simlo','budget_interaction_simhi','budget_KL','pred_interaction','vs_exchange','exact_minimax4']].round(3).to_string(index=False))
if __name__=='__main__':main()