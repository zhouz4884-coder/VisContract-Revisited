"""Test support overlap with equal-use controls. No images or labels are required in inference."""
from outcomes import R,P,j,ci,sha,answer,pd,np,json
import sys
from strict_control import gate
def run(k):
    d=j('Cover'+k);rows=[]
    for x in d['items']:
        pred=x['output'];scores=x['scores']
        assert x['dup'] and pred['original']==pred['repeat']
        gate(scores,'original','repeat')
        r=dict(qid=x['qid'],image=x['src'],dataset=x['dataset'],N=x['n'],m=x['m'])
        for tag,z in pred.items():
            s,_=answer(r['qid'],z['text']);r[tag]=100*s
            r['kl_'+tag]=np.mean(scores[tag]['kl'])
            r['ml_'+tag]=np.mean(scores[tag]['margin'])
            r['eos_'+tag]=z['eos']
        for f in ['','kl_','ml_']:
            r[f+'disjoint']=.5*(r[f+'AB']+r[f+'BA'])
            r[f+'equal']=.5*(r[f+'AA']+r[f+'BB'])
            z=1 if f!='kl_' else -1
            r[f+'benefit']=z*(r[f+'disjoint']-r[f+'equal'])
            r[f+'against_orig']=z*(r[f+'disjoint']-r[f+'original'])
            r[f+'excess']=z*(r[f+'a']+r[f+'b']-r[f+'original']-r[f+'full'])
        rows.append(r)
    tab=pd.DataFrame(rows);assert tab.qid.is_unique
    tab.to_csv(R/('Cover'+k+'_scores.csv'),index=False)
    sm=dict(model=k,raw=sha(R/('Cover'+k+'.json')),rule=d['env']['rules']['pairs']['proposed'],out={})
    for name,group in tab.groupby('dataset'):
        z=group.groupby('image').mean(numeric_only=True)
        res=dict(questions=len(group),pages=len(z))
        for f in ['','kl_','ml_']:
            for s in ['original','equal','disjoint','excess','benefit','against_orig','full']:
                res[f+s]=ci(z[f+s].values)
        sm['out'][name]=res
        print(k,name,'contrast',res['benefit'],'vs original',res['against_orig'],'KL',res['kl_benefit'])
    (R/('Cover'+k+'_summary.json')).write_text(json.dumps(sm,indent=1)+'\n')
if __name__=='__main__':
    for n in sys.argv[1:]:run(n)
