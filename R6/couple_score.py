"""One sample per page even when the source has 17 readers."""
from score import get,put,grade,tab,digest,P,R
import numpy as np,pandas as pd,json,sys
def analyze(tag):
    name='Couple'+tag;v=get(name);env=v['env']
    out=[];groups=env['groups']
    assert len(groups['G'])==len(groups['peer']) and len(v['items'])==192
    for r in v['items']:
        assert r['control'] and r['answers']['Gaa']==r['answers']['repeat'] and r['kl']['Gaa']==r['kl']['repeat']
        rec=dict(image=r['src'],qid=r['qid'],task=r['set'])
        for lab,g in groups.items():
            joint=np.mean(r['kl'][lab+'aa'])
            additive=np.mean(r['additive'][lab])
            separate=sum(np.mean(r['single'][str(i)])for i in g)
            values=dict(joint=joint,separate=separate,extra=joint-separate,C=additive-separate,F=joint-additive,
                        drop=grade(r['qid'],r['answers']['full']['text'])-grade(r['qid'],r['answers'][lab+'aa']['text']))
            if lab!='A':
                for key in ('aa','bb','ab','ba','union'):
                    values[key]=grade(r['qid'],r['answers'][lab+key]['text'])
                    values['kl_'+key]=np.mean(r['kl'][lab+key])
                for pref,factor in [('',1),('kl_',-1)]:
                    shared=.5*(values[pref+'aa']+values[pref+'bb'])
                    cross=.5*(values[pref+'ab']+values[pref+'ba'])
                    values[pref+'shared']=shared;values[pref+'cross']=cross
                    values[pref+'benefit']=factor*(cross-shared)
                    values[pref+'union_gain']=factor*(values[pref+'union']-cross)
            rec.update({lab+'_'+k:v for k,v in values.items()})
        for test in ['peer','A']:
            for key in ('joint','separate','extra','drop','F','C')+ (('benefit','kl_benefit') if test=='peer' else ()):
                rec['vs_'+test+'_'+key]=rec['G_'+key]-rec[test+'_'+key]
        out.append(rec)
    f=pd.DataFrame(out);assert f.image.is_unique and f.qid.is_unique
    f.to_csv(R/(name+'_scores.csv'),index=False)
    summary=[]
    for task,g in f.groupby('task'):
        r=dict(tag=tag,task=task,global_users=len(groups['G']),local_users=len(groups['A']))
        for key in list(g)[3:]:tab(r,key,g[key],4)
        summary.append(r)
        print(tag,task,{k:round(r[k],3)for k in ('G_joint','G_separate','G_C','G_F','peer_joint','A_joint','G_benefit','G_union_gain','G_kl_benefit','vs_peer_drop')})
    put(name+'_summary',dict(raw=digest(R/(name+'.json')),rows=summary))
if __name__=='__main__':
    for name in sys.argv[1:]:analyze(name)
    s=[q for p in R.glob('Couple?_summary.json')for q in json.loads(p.read_bytes())['rows']]
    if s:pd.DataFrame(s).to_csv(R/'couple.csv',index=False)