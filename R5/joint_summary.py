"""Cold projected prefill in one vs. two passes. Matched control implementation and native-subset outputs."""
from probe_summary import P,R,j,ci,sha
from mini_summary import grade
from board import cij
import json,pandas as pd,numpy as np
def run():
    v=j('JointG');mini=j('FilesMini');ring=j('RRing');pr=j('ReplayG')
    assert v['env']['source']==pr['env']['source'] and v['env']['ring']==ring['env']['origin']
    assert v['env']['script']==sha(P/'joint_projection.py')
    assert len(v['items'])==len(mini['items'])==len(ring['items'])==384
    observations=[];records=[]
    for x,m,b in zip(v['items'],mini['items'],ring['items']):
        assert x['src']==m['src']==b['src'] and len(x['rows'])==len(m['rows'])==len(b['rows'])
        for y,z,w in zip(x['rows'],m['rows'],b['rows']):
            key=y['qid'];assert key==z['qid']==w['qid']
            u=y['trials'][0]['joint']['y']
            r=dict(qid=key,image=x['src'],task=x['set'],score=100*grade(key,u['text']),same=int(u==z['replay']),
                   prior=100*grade(key,z['replay']['text']),eos=int(u['eos']))
            if z['native']is not None:r['native']=int(u['ids']==z['native']['ids']and u['eos']==z['native']['end'])
            records.append(r)
            if len(y['trials'])==2:
                for q,trial in enumerate(y['trials']):
                    for name,stat in trial.items():
                        if name in ('split','hot'):assert stat['y']==z['replay']
                        elif name=='ring':assert stat['y']==w['y']
                        elif name=='sqrt':
                            assert all(stat['y'][k]==z['output'][name][k]for k in ['ids','eos','text'])
                        observations.append(dict(task=x['set'],image=x['src'],qid=key,repeat=q,arm=name,
                                        first_ms=stat['ms'],total_ms=stat['total'],peak=stat['peak']))
    f=pd.DataFrame(records);g=pd.DataFrame(observations);assert f.qid.is_unique and len(f)==480
    assert g.qid.nunique()==48 and g.image.nunique()==36 and len(g)==48*5*2
    f.to_csv(R/'joint_scores.csv',index=False);g.to_csv(R/'joint_times.csv',index=False)
    med=g.groupby('arm')[['first_ms','total_ms','peak']].median()
    print(med.to_string());print(f.groupby('task')[['score','prior','same']].mean().round(4).to_string())
    d=dict(raw=sha(R/'JointG.json'),n=len(f),same=int(f.same.sum()),n_nat=int(f.native.count()),native=int(f.native.sum()),
         median=med.to_dict(orient='index'),timing_images=36,timing_questions=48)
    block=g.groupby(['image','arm']).first_ms.mean().unstack()
    for key in ('ring','sqrt','split','hot'):d['joint_minus_'+key]=ci((block.joint-block[key]).values)
    print(d['n_nat'],d['native'],d['same'],d['joint_minus_ring'])
    (R/'joint.json').write_text(json.dumps(d,indent=1)+'\n')
if __name__=='__main__':run()