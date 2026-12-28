"""Matched image vs plain-text factual retrieval. The unit is the table, not a token."""
from pathlib import Path
import json,sys
import pandas as pd,numpy as np
from score import P,R,tab,get,put,digest
sys.path.insert(0,str(P/'Modality'))
import score_pairs
def analyze(tag):
    name='Pair'+tag;d=get(name);env=d['env']
    assert env['archive']==digest(P/'Modality/pair64.zip')and env['questions']==digest(P/'Modality/pair64.json')
    rows=[]
    for x in d['items']:
        u=dict(qid=x['qid'],image=x['src'],tag=tag)
        for mode in ['image','text']:
            y=x[mode];info=y['info']
            assert info['length']+24<env['prior']['window']
            u[mode+'_N']=info['n'];u[mode+'_top']=int(y['top']);u[mode+'_kl']=y['drift']
            if y['generated'] is not None:u[mode+'_native']=int(y['generated']==y['erase']['full'])
            for lvl in ('erase','thin'):
                pred=y[lvl];assert pred['full']==pred['repeat']
                stats={k:100*score_pairs.score_id(x['qid'],z['text'])for k,z in pred.items()}
                for k,v in stats.items():u[mode+'_'+lvl+'_'+k]=v
                for kind,z in [('drop',-1),('keep',1)]:
                    gain=z*(stats[kind+'_center']-.5*(stats[kind+'_left']+stats[kind+'_right']))
                    u[mode+'_'+lvl+'_'+kind]=gain
        for stage in ('erase','thin'):
            for t in ('drop','keep'):
                label=stage+'_'+t
                u['delta_'+label]=u['image_'+label]-u['text_'+label]
        rows.append(u)
    f=pd.DataFrame(rows)
    assert f.image.is_unique and f.qid.is_unique and len(f)==64
    f.to_csv(R/(name+'_scores.csv'),index=False)
    d=dict(tag=tag,tables=64)
    for k in list(f)[3:]:
        if k.endswith(('keep','drop')):tab(d,k,f[k],6)
        else:d[k]=float(f[k].mean())
    for label in ('image','text'):
        d[label+'_kl_max']=float(f[label+'_kl'].max())
        print(tag,label,*(round(d[label+'_'+k],3)for k in ['N','top','kl_max','native','erase_full','erase_none','erase_drop','erase_keep','thin_drop','thin_keep']))
    print('image minus text',[[d['delta_erase_'+k+x]for x in ('','_family_lo','_family_hi')]for k in ['drop','keep']])
    put(name+'_summary',dict(sha=digest(R/(name+'.json')),rows=[d]))
if __name__=='__main__':
    for name in sys.argv[1:]:analyze(name)
    rows=[r for p in R.glob('Pair?_summary.json')for r in json.loads(p.read_bytes())['rows']]
    if rows:pd.DataFrame(rows).to_csv(R/'paired.csv',index=False)