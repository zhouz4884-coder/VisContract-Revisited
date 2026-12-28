"""Fresh parent-level location contrasts, fixed even if the hypothesis is false."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd
from probe_summary import R,P,j,ci,sha
from board import cij
from strict_control import gate
sys.path.insert(0,str(P/'Doc_phase'))
import score_phase
def run(tag):
    name='Phase'+tag;v=j(name);env=v['env']
    assert env['archive']==sha(P/'Doc_phase/doc_phase96.zip') and env['questions']==sha(P/'Doc_phase/doc_phase96.json')
    old=json.loads((P/'Doc_holdout/doc_fresh96.json').read_bytes());avoid={x['sha']for x in old}
    cases=json.loads((P/'Doc_phase/doc_phase96.json').read_bytes())
    seen=set(r['image']for r in j('Cal'+tag)['items'])
    rows=[]
    assert len(v['items'])==96
    for i,e in enumerate(v['items']):
        assert e['index']==i and e['src']==cases[i]['sha'] and e['qid']==cases[i]['qs'][0]['id']
        assert e['src']not in avoid|seen
        c=e['critical'];a=e['application']
        row=dict(qid=e['qid'],image=e['src'],index=i,N=c['N'],length=c['limit'],native=int(c['first']))
        assert c['output']['full']==c['output']['repeat']
        row['gap']=gate(c['metrics'],'full','repeat')
        for k,y in c['output'].items():
            if k=='repeat':continue
            row[k]=100*score_phase.score_id(e['qid'],y['text'])
            row['kl_'+k]=c['metrics'][k]['kl'][0]
        if a is not None:
            assert a['output']['sqrt_random']['ids']==a['output']['duplicate']['ids']
            assert max(a['group_bytes'].values())<=a['limit']
            for k,y in a['output'].items():
                if k=='duplicate':continue
                row['use_'+k]=100*score_phase.score_id(e['qid'],y['text'])
                row['usekl_'+k]=y['kl']
        rows.append(row)
    f=pd.DataFrame(rows);assert f.qid.is_unique and f.image.is_unique
    means={}
    for pref in ('drop_','keep_','kl_drop_','kl_keep_'):
        s=1 if pref in ('keep_','kl_drop_') else -1
        alt=(f[pref+'left']+f[pref+'right'])/2
        f[pref+'effect']=s*(f[pref+'center']-alt)
        f[pref+'vs_last']=s*(f[pref+'center']-f[pref+'last'])
        f[pref+'vs_first']=s*(f[pref+'center']-f[pref+'first'])
    if 'use_bf' in f:
        for typ in ('random','top'):
            target=f['use_center_'+typ]
            f['use_'+typ+'_vs_neighbors']=target-(f['use_left_'+typ]+f['use_right_'+typ])/2
            for u in ['last','flat','sqrt','first']:f['use_'+typ+'_vs_'+u]=target-f['use_'+u+'_'+typ]
        assert f.length.max()<1024
    for m in list(f)[3:]:cij(means,m,ci(f[m].values))
    summary=dict(tag=tag,raw=sha(R/(name+'.json')),length_max=int(f.length.max()),n=len(rows),max_kl_gap=float(f.gap.max()),**means)
    f.to_csv(R/(name+'_scores.csv'),index=False)
    (R/(name+'_summary.json')).write_text(json.dumps(summary,indent=1)+'\n')
    for k in ('drop_','keep_'):
        print(tag,k,[round(means[k+b],3)for b in ['left','center','right','first','last','effect','effect_low','effect_high','vs_last']])
    if 'use_bf' in f:
        for k in ('top','random'):
            print(tag,k,[round(means['use_'+b+'_'+k],3)for b in ['left','center','right','first','last','flat','sqrt']])
if __name__=='__main__':
    for t in sys.argv[1:]:run(t)
    data=[json.loads(q.read_bytes()) for q in sorted(R.glob('Phase?_summary.json'))]
    if data:pd.DataFrame(data).to_csv(R/'phase.csv',index=False)