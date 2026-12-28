"""Checks candidate pair fixed, no calibration-page overlap, all intensity and codec controls."""
from probe_summary import sha,R,ci,j
from board import cij
import sys,json,pandas as pd,numpy as np
def run(tag):
    name='Robust'+tag;v=j(name);env=v['env'];seeds={r['image']for r in j('Cal'+tag)['items']}
    rows=[]
    for item in v['items']:
        assert item['control'] and item['src'] not in seeds
        for k in env['modes']:
            d=dict(task=item['set'],image=item['src'],qid=item['qid'],mode=k)
            for group in ('pred','tail'):
                vals=np.asarray(item['cost'][k][group])
                base,a,b,joint=vals
                e=joint-a-b+base
                d[group+'_E']=e.mean();d[group+'_first']=e[0]
                d[group+'_joint']=(joint-base).mean();d[group+'_solo']=(a+b-2*base).mean()
            if env['pairs']['proposed']==env['pairs']['tail']:assert d['pred_E']==d['tail_E']
            d['E_gap']=d['pred_E']-d['tail_E'];d['joint_gap']=d['pred_joint']-d['tail_joint']
            rows.append(d)
    f=pd.DataFrame(rows)
    assert len(f)==79*6 and f.image.nunique()==79 and not f.duplicated(['qid','mode']).any()
    assert dict(f.groupby('task').image.nunique())=={'cal':20,'doc':27,'chart':32}
    base=f[f['mode']=='base'].set_index('image')['pred_E']
    f['change']=f.pred_E-f.image.map(base)
    f.to_csv(R/(name+'_metrics.csv'),index=False)
    stats=[]
    for (task,mode),h in f.groupby(['task','mode']):
        item=dict(task=task,mode=mode,tag=tag,n=len(h),n_positive=int((h.pred_E>0).sum()))
        for z in ('pred_E','pred_first','tail_E','E_gap','joint_gap','pred_joint','pred_solo','tail_joint','change'):
            cij(item,z,ci(h[z].values))
        stats.append(item)
    (R/(name+'_summary.json')).write_text(json.dumps(dict(input_sha=sha(R/(name+'.json')),metrics=stats),indent=1)+'\n')
    p=pd.DataFrame(stats)
    print(tag,p.pivot(index='task',columns='mode',values='pred_E').round(3).to_string())
def pool():
    data=[]
    for f in sorted(R.glob('Robust?_summary.json')):data+=json.loads(f.read_bytes())['metrics']
    if data:pd.DataFrame(data).to_csv(R/'robust.csv',index=False)
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
    pool()