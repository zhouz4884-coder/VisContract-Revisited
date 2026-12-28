"""Paired lag stress tests; score only on workstation."""
from score import P,R,get,put,digest,tab
import pandas as pd,json,numpy as np,sys
sys.path[:0]=[str(P.parent/'R5'/'Doc_ring'),str(P.parent/'R5'/'ChartQA_holdout')]
import score_ring as doc,score_fresh as chart
def run(name):
    v=get(name);tag=v['env']['key'];rows=[]
    for q in v['items']:
        grade=doc.score_id if q['set']=='dev'else chart.score_id
        for key,u in q['trials'].items():
            r=dict(tag=tag,task='doc'if q['set']=='dev'else'chart',image=q['src'],qid=q['qid'],label=key,gap=u['gap'],N=u['image_positions'],length=u['length'])
            for z in ['normal','blocked']:
                c=u[z]
                assert c['global_see']==1 and c['local_see']==float(key!='outside')
                for k,w in c['out'].items():
                    r[z+'_'+k]=100*grade(q['qid'],w['text'])
                    r[z+'_trunc_'+k]=int(not w['eos'])
                r[z+'_top']=int(c['top']);r[z+'_drift']=c['kl_native']
                if key=='outside':assert c['out']['full']==c['out']['no_local'] and c['out']['no_global']==c['out']['blind']
            r['direct_after']=r['normal_full']-r['normal_blind']
            r['global_loss']=r['normal_full']-r['normal_no_global']
            r['local_loss']=r['normal_full']-r['normal_no_local']
            r['relay_gain']=r['normal_blind']-r['blocked_blind']
            r['early_if_full']=r['normal_full']-r['blocked_full']
            r['direct_if_none']=r['blocked_full']-r['blocked_blind']
            r['joint']=r['normal_full']-r['blocked_blind']
            assert abs(r['joint']-r['direct_after']-r['relay_gain'])<1e-7
            rows.append(r)
    f=pd.DataFrame(rows);assert len(f)==96 and f.image.nunique()==32 and f.qid.nunique()==32
    f.to_csv(R/(name+'_scores.csv'),index=False)
    summary=[]
    for (task,lag),g in f.groupby(['task','label']):
        rec=dict(tag=tag,task=task,lag=lag,n=len(g),min_length=int(g.length.min()),max_length=int(g.length.max()),min_gap=int(g.gap.min()),max_gap=int(g.gap.max()))
        for k in list(g)[8:]:tab(rec,k,g[k],6)
        summary.append(rec)
    print(pd.DataFrame(summary)[['tag','task','lag','normal_full','normal_blind','blocked_blind','global_loss','local_loss','relay_gain','normal_top']].round(2).to_string(index=False))
    put(name+'_summary',dict(rows=summary,sha=digest(R/(name+'.json'))))
def pool():
    d=[r for f in [R/(j+'_summary.json') for j in ('LateG','LateFixK','LateN')] if f.is_file()for r in json.loads(f.read_bytes())['rows']]
    if d:pd.DataFrame(d).to_csv(R/'late.csv',index=False)
if __name__=='__main__':
    for job in sys.argv[1:]:run(job)
    pool()