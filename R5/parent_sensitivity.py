"""Reaggregate all original Doc-B evidence after removing overlap at parent-document level."""
from probe_summary import P,R,sha,ci,j
import json,sys,pandas as pd,numpy as np
from board import order
from fixed_slice import sample
f=P/'Doc_holdout'/'old_doc_parent.json'
ledger=json.loads(f.read_bytes());keep=set(ledger['keep_val_qids']);removed=set(ledger['drop_val_qids'])
parent=ledger['qid_to_parent']
def source_sets():
    cal={t['qid'] for t in j('CalQ')['items']}
    assert len(cal)==12
    old={t['qid'] for t in j('ValQ')['items'] if t['set']=='doc'}
    bad={k for k in old if parent[k] in {parent[u]for u in cal}}
    assert bad==removed and old-bad==keep and len(set(parent[k]for k in keep))==len(keep)==24
    return cal,old
def means(a):return np.asarray(a).mean()
def raw(tag):
    d=[]
    for t in j('Val'+tag)['items']:
        if t['set']!='doc':continue
        row=dict(qid=t['qid'],tag=tag)
        for c in t['checks']:
            for k in c['tags']:
                row[k+'_E']=means(c['hi']['E']);row[k+'_matched']=means(c['matched'])
        row['pair_minus_tail']=row['proposed_E']-row['tail_E'];d.append(row)
    return pd.DataFrame(d)
def run():
    cal,old=source_sets()
    rows=[];queue=[]
    def add(z,key,tag,names):
        assert len(z)==27 and set(z.qid)==old,(key,tag,len(z))
        tab=z[z.qid.isin(keep)].copy();tab['parent']=tab.qid.map(parent)
        u=tab.groupby('parent')[names].mean()
        assert len(u)==24
        for k in names:
            row=dict(tag=tag,study=key,metric=k,old=float(z[k].mean()),parents=len(u))
            for term,v in zip(('mean','lo','hi','simlo','simhi'),sample(u[k].values)):row[term]=v
            rows.append(row)
        if key=='Task':queue.append(u.assign(tag=tag))
    for t in order:
        assert {x['qid'] for x in j('Cal'+t)['items']}==cal
        add(raw(t),'Val',t,['proposed_E','tail_E','pair_minus_tail','proposed_matched'])
        for label,sfx,measures in [
          ('Task','scores',['pred_interaction','budget_interaction','budget_KL','weighted-prefix','weighted-direct','lastAB-weakAB','pred_strict_ids']),
          ('Patch','metrics',['E','C','F','kl_d_med','kl_pi_med','kl_mass_med']),
          ('Flow','metrics',['interaction','curvature','Bregman','aligned_attention','aligned_mlp','aligned_norm']),
          ('Source','metrics',['kl_E','kl_score','kl_att','kl_mlp','kl_norm','kl_delA','kl_delM','kl_att_minus_mlp']),
          ('Reverse','metrics',['small','large','slope']),
          ('Cover','scores',['benefit','against_orig','kl_benefit','kl_against_orig']),
          ('Precision','metrics',['all22','K3','V3','adaptive','K3-V3','adaptive-K3']),
          ('Code','scores',['raw','count','naive','sqrt','mean','fit','ls3','taylor','count-raw','count-naive']),
          ('Post','metrics',['plain_kl','mean_kl','taylor_kl','minmax_count_kl','ls3_kl'])]:
            path=R/(label+t+'_'+sfx+'.csv')
            if not path.exists():continue
            u=pd.read_csv(path,dtype={'qid':str})
            u=u[u['dataset' if 'dataset' in u else 'task']=='doc'].copy()
            for k in measures:
                if '-' in k:
                    a,b=k.split('-');u[k]=u[a]-u[b]
            if label=='Task':
                u['budget_KL']=u.kl_hazard+u.kl_exchange-u.kl_shift1-u.kl_shift2
                for k in measures:
                    if k!='budget_KL':u[k]*=100
            add(u,label,t,[k for k in measures if k in u])
    z=pd.concat(queue).reset_index().set_index(['parent','tag'])
    for label,w in [('causal',{t:1/6 for t in 'Q3ILHG'}),('lineage',{'Q':.1,'I':.1,'3':.2,'L':.2,'H':.2,'G':.2}),('independent',{k:1/3 for k in 'LHG'})]:
        g=sum(w[k]*z.xs(k,level='tag') for k in w)
        for name in g:
            d=dict(tag=label,metric=name,study='Task',parents=24)
            for k,v in zip(('mean','lo','hi','simlo','simhi'),sample(g[name].values)):d[k]=v
            rows.append(d)
    frame=pd.DataFrame(rows);frame.to_csv(R/'parent24.csv',index=False)
    print('source map',sha(f),len(rows),'rows')
    print(frame[(frame.metric=='proposed_E')|((frame.metric=='budget_interaction')&frame.tag.str.len().gt(1))][['tag','metric','old','mean','lo','hi','simlo','simhi']].round(3).to_string(index=False))
if __name__=='__main__':run()