"""Read actual-file paired tests, including verification of the frozen calibration decision."""
from probe_summary import j,ci,sha,R,P
from outcomes import answer
from board import cij
import pandas as pd,numpy as np,json,sys
def score(tag):
    name='Gain'+tag
    v=j(name);t=j('Tune'+tag);old=j('Files'+tag)
    env=v['env'];policy=t['env'];selected=env['chosen'];corner=env['corner']
    assert old['env']['source']==env['source'] and env['visual_removed'] and policy['schedule']==old['writer']['layout']
    assert selected==policy['selected'] and corner==policy['corner']
    assert len(t['items'])==12 and policy['calibration']==[x['src']for x in t['items']]==[x['image']for x in j('Cal'+tag)['items']]
    assert len(v['items'])==len(old['items'])==168
    names=list(policy['parameters']);cal=np.array([x['kl'] for x in t['items']])
    assert np.allclose(cal.mean(0),[policy['mean'][k]for k in names],atol=1e-6)
    assert policy['mean'][selected]==min(policy['mean'].values())
    assert all(0<=x<=1 for x in policy['theta']) and env['eta']['gain']==policy['theta']
    assert env['coeff']==__import__('hashlib').sha256((json.dumps(policy,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
    rows=[]
    for x,y in zip(v['items'],old['items']):
        assert x['duplicate'] and x['src']==y['src'] and x['index']==y['index'] and x['set']==y['tag'] and x['N']==y['N']
        assert x['src']not in set(policy['calibration'])
        assert x['file']==y['cost']['weighted']['sha'] and x['bytes']==y['cost']['weighted']['bytes']
        assert len(x['rows'])==len(y['rows'])==2
        for u,z in zip(x['rows'],y['rows']):
            assert u['qid']==z['qid'];out=u['out']
            assert out['repeat']==out['raw']
            for k in names:
                for w in names:
                    if env['eta'][k]==env['eta'][w]:assert out[k]==out[w]
            single=z['output']['weighted']
            rec=dict(image=x['src'],qid=u['qid'],task=x['set'],bytes=x['bytes'],agree=int(single['ids']==out['raw']['ids']and single['eos']==out['raw']['eos']))
            for k,ans in {**out,'selected':out[selected],'corner':out[corner],'single':single,'replay':z['replay']}.items():
                rec[k]=100*float(answer(u['qid'],ans['text'])[0]);rec['trunc_'+k]=int(not ans['eos'])
            rows.append(rec)
    f=pd.DataFrame(rows);assert f.qid.is_unique and f.image.nunique()==168
    f.to_csv(R/(name+'_scores.csv'),index=False)
    stats=[]
    for k,g in f.groupby('task'):
        d=dict(tag=tag,task=k,n=len(g),images=g.image.nunique(),selected_arm=selected,corner_arm=corner,
            theta_h=policy['theta'][0],theta_l=policy['theta'][1],gap=policy['fit']['gap'],predicted=policy['fit']['kl'],
            agreed=int(g.agree.sum()),**{'cal_'+u:m for u,m in policy['mean'].items()})
        for label in names+['naive','selected','corner','single','replay']:
            d[label]=float(g[label].mean());d['trunc_'+label]=int(g['trunc_'+label].sum())
        for a,b in [(u,'raw')for u in names[1:]+['naive','selected','corner','single','replay']]+[('gain','corner'),('selected','corner'),('both','naive'),('both','hi'),('both','lo')]:
            gap=g[a]-g[b]
            cij(d,a+'-'+b,ci(gap.groupby(g.image).mean().values))
        d['contrast']=d['both']-d['hi']-d['lo']+d['raw']
        stats.append(d)
        print(tag,k,selected,*(round(d[z],3)for z in ['theta_h','theta_l','raw','naive','hi','lo','both','gain','selected','selected-raw_low','selected-raw_high']))
    (R/(name+'_summary.json')).write_text(json.dumps(dict(raw=sha(R/(name+'.json')),tune=sha(R/('Tune'+tag+'.json')),rows=stats),indent=1)+'\n')
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag)
    s=[]
    for f in sorted(R.glob('Gain?_summary.json')):s+=json.loads(f.read_bytes())['rows']
    if s:pd.DataFrame(s).to_csv(R/'gain.csv',index=False)