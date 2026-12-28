"""Hold-out evaluation with separate true source files, paired by page, including repeated questions."""
from pathlib import Path
import sys,json
from score import get,put,tab,P,R,digest
import pandas as pd,numpy as np
sys.path[:0]=[str(P.parent),str(P.parent/'R5'/'Doc_phase')]
from read_trials import grade as previous
from score_phase import score_id
def grade(key,txt):
    return 100*float(score_id(key,txt)if key.startswith('docphase:')else previous(key,txt)[0])
def run():
    w=get('IssueB');r=get('ReadB');j=get('PriceFixB')
    assert w['attestation']['env']==r['env']['origin'] and r['env']['vision_removed']
    assert w['env']['script']==r['env']['script']==digest(P/'source_file.py')
    assert w['env']['calibration']==j['attestation']['env']
    opts=w['env']['selection'];plan=w['env']['prior']
    a=set(t['src']for t in j['items'])|set(t['src']for t in j['env']['cal'])
    assert len(w['items'])==len(r['items'])==144
    pages=[];rows=[]
    for page,ans in zip(w['items'],r['items']):
        assert page['src']not in a
        N=page['N'];s=page['s'];m=page['m']
        assert len(page['rows'])==len(ans['rows'])==(1 if page['set']=='doc'else 2)
        prices=plan['price'];head=4*(10+plan['n']+len(prices)*3)
        cost=page['storage'];assert len(set(v['bytes']for v in cost.values()))==1
        for k,indices in opts.items():
            expected=head+sum(p*(s+(N if i in indices else m)) for i,p in enumerate(prices))
            assert expected==cost[k]['bytes']==ans['storage'][k]['bytes']
            assert cost[k]['sha']==ans['storage'][k]['sha']
        pages.append(dict(set=page['set'],image=page['src'],N=N,rows_thin=m,common=sum(prices)*s,header=head,
                image_bytes=cost['structural']['charged'],dense=page['dense'],stored=cost['structural']['bytes']))
        for d,b in zip(page['rows'],ans['rows']):
            key=d['qid'];assert key==b['qid']
            q=dict(task=page['set'],image=page['src'],qid=key)
            if d['native']:q['native_match']=int(d['native']==d['diag']['bf'])
            for k,v in {**d['diag'],**b['answers']}.items():
                k='only_4_9' if k=='all_thin'else k
                q[k]=grade(key,v['text']);q['trunc_'+k]=int(not v['eos'])
            q['same_simulated']=int(d['diag']['all_global_dense']==b['answers']['structural'])
            rows.append(q)
    u=pd.DataFrame(pages);v=pd.DataFrame(rows)
    assert len(v)==192 and v.qid.is_unique and u.image.is_unique
    u.to_csv(R/'source_files.csv',index=False);v.to_csv(R/'source_answers.csv',index=False)
    table=[]
    for task,g in v.groupby('task'):
        h=u[u.set==task]
        d=dict(task=task,n=len(g),pages=len(h),pct=100*h.stored.sum()/h.dense.sum(),same=int(g.same_simulated.sum()),
               native_agree=int(g.native_match.sum()),native_n=int(g.native_match.count()),min_bytes=int(h.stored.min()),max_bytes=int(h.stored.max()))
        for k in ('structural','exchange','writer','joint','bf','only_self','only_readers','one_source','all_global_dense',
            'self_thin','readers_thin','only_4_9','reader_19','reader_24','reader_29','reader_34'):
            d[k]=float(g[k].mean())
        for m,k in [('structural','exchange'),('joint','writer'),('structural','joint'),('bf','only_self'),('bf','only_readers'),
                    ('bf','one_source'),('all_global_dense','self_thin'),('all_global_dense','readers_thin'),('bf','reader_24')]:
            tab(d,m+'-'+k,(g[m]-g[k]).groupby(g.image).mean().values,6)
        print(task, {k:round(d[k],3)for k in ('pct','structural','exchange','writer','joint','bf','only_self','only_readers','one_source','same','native_agree','native_n')})
        table.append(d)
    pd.DataFrame(table).to_csv(R/'source_confirmation.csv',index=False)
if __name__=='__main__':run()