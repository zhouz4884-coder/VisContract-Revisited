"""End-task and within-context causal aggregation. All inference bundles are label-free."""
from pathlib import Path
from strict_control import gate
import json,csv,sys,hashlib,numpy as np,pandas as pd
from probe_summary import ci,sha,R,P,j
sys.path.insert(0,str(P.parent/'R4'));sys.path.insert(0,str(P/'ChartQA'))
from rscore import grade
def answer(qid,text):
    if qid.startswith('chart:'):
        import score_chart
        return float(score_chart.score_id(qid,text)),None
    return grade(qid,text)
def by_source(frame,c):return frame.groupby('image',sort=True)[c].mean().values
def groups(data):
    for label,frame in data.groupby('dataset'):
        yield label,frame
        if label=='chart':
            for r in (0,1):
                yield ('human' if r==0 else 'generated'),frame[frame['ordinal']%2==r]
def task(name):
    z=j(name);env=z['env'];rows=[];o=[];p=env['schedule']
    for e in z['items']:
        assert e['dup'] and e['output']['full']==e['output']['repeat']
        rec=dict(qid=e['qid'],ordinal=e['index'],image=e['image'],N=e['n'],dataset=e['set'],native_first=int(e['ctl']['native_replay_same']),
                 teacher_match=int(e['first']),repeat=int(e['rep']))
        if e['native']:
            rec['native_id_same']=int(e['native']['ids']==e['output']['bf']['ids'] and e['native']['eos']==e['output']['bf']['eos'])
        for k,y in e['output'].items():
            score,exact=answer(e['qid'],y['text'])
            rec[k]=score;rec['eos_'+k]=int(y['eos']);rec['len_'+k]=len(y['ids']);rec['kl_'+k]=e['metrics'][k]['kl'][0]
            rec['agree_'+k]=int(e['output']['bf']['ids']==y['ids'] and e['output']['bf']['eos']==y['eos'])
        for lab,a,b in [('pred','weakA','weakB'),('last','lastA','lastB')]:
            pair='weakAB' if lab=='pred' else 'lastAB'
            rec[lab+'_interaction']=rec[a]+rec[b]-rec[pair]-rec['full']
            rec[lab+'_strict']=int(min(rec['full'],rec[a],rec[b])>=1-1e-8 and rec[pair]==0)
            rec[lab+'_strict_ids']=int(rec[lab+'_strict'] and e['output'][a]['ids']==e['output'][b]['ids']==e['output']['full']['ids'])
        rec['budget_interaction']=rec['shift1']+rec['shift2']-rec['exchange']-rec['hazard']
        rec['quant_interaction']=rec['V2']+rec['K2']-rec['full']-rec['bf']
        rows.append(rec)
        for i,x in enumerate(e['obs']):o.append(dict(qid=e['qid'],image=e['image'],dataset=e['set'],layer=i,**x))
    data=pd.DataFrame(rows);obs=pd.DataFrame(o)
    assert data.qid.is_unique and len(obs)==env['L']*len(data)
    data.to_csv(R/(name+'_scores.csv'),index=False);obs.to_csv(R/(name+'_KVs.csv'),index=False)
    raw={'sha':sha(R/(name+'.json')),'model':env['name'],'layout':p,'n':len(rows),'subsets':{}}
    for label,frame in groups(data):
        stat={'images':int(frame.image.nunique()),'questions':len(frame),'scores':{},'ci':{},'trunc':{},'details':{}}
        methods=list(z['items'][0]['output'])
        for k in methods:
            stat['scores'][k]=round(100*frame[k].mean(),4);stat['trunc'][k]=int((frame['eos_'+k]==0).sum())
        for metric in ['pred_interaction','last_interaction','quant_interaction','budget_interaction']:
            stat['ci'][metric]=ci(100*by_source(frame,metric))
        for h in ['pred_strict','last_strict','pred_strict_ids','last_strict_ids','native_first','teacher_match','repeat']:
            stat[h]=int(frame[h].sum())
        for i,u in [('weighted','prefix'),('direct','prefix'),('restore','prefix'),('weighted','direct'),('guard','direct'),
                    ('bf','full'),('bf','K2'),('bf','V2'),('K2','V2'),('full','weakAB'),('lastAB','weakAB'),('exchange','hazard')]:
            d=frame[i]-frame[u];key=i+'-'+u
            stat['ci'][key]=ci(100*d.groupby(frame.image).mean().values)
            stat['details'][key]=[int((d>1e-9).sum()),int((d< -1e-9).sum())]
        if 'native_id_same' in frame:
            stat['generated_matches']=[int(frame.native_id_same.sum()),int(frame.native_id_same.count())]
        raw['subsets'][label]=stat
        print(name,label,{k:stat['scores'][k] for k in ['bf','full','K2','V2','prefix','direct','weighted','weakAB','lastAB']},stat['ci']['pred_interaction'])
    (R/(name+'_summary.json')).write_text(json.dumps(raw,indent=1)+'\n')
    return raw
def patch(name):
    z=j(name);env=z['env'];rows=[]
    for r in z['items']:
        m=r['metrics'];rm=r['rms']
        assert r['controls']
        for plain,copy in (('10','self10'),('11','self11'),('00','full2')):gate(m,plain,copy)
        record=dict(qid=r['qid'],image=r['src'],dataset=r['set'],teacher_match=r['teacher_match'])
        for what in ('kl','margin'):
            # sign convention: larger = worse; for margin, negate first.
            d={k:np.array(vals[what])*(1 if what=='kl' else -1) for k,vals in m.items()}
            eff=d['11']-d['10']-d['01']+d['00']
            for key in ['d','pi','mass']:
                recover_high=d[key+'10']-d['10'];recover_low=d[key+'11']-d['11']
                med=recover_high-recover_low
                remain=d[key+'11']-d[key+'10']-d['01']+d['00']
                assert np.max(np.abs(eff-med-remain))<1e-5
                for k,v in [('high',recover_high),('low',recover_low),('med',med),('rem',remain)]:
                    record[what+'_'+key+'_'+k]=float(v.mean())
            record[what+'_E']=float(eff.mean())
            if what=='margin':
                # Denominator freeze is an arithmetic sensitivity; output weight remains unchanged.
                m0={k:d[k]*np.array(rm[k])/np.array(rm['00']) for k in ['00','10','01','11']}
                fixed=m0['11']-m0['10']-m0['01']+m0['00']
                record['fixed_scale']=float(fixed.mean());record['scale_term']=float((eff-fixed).mean())
        record.update({k:float(np.mean(v))for k,v in r['decomp'].items()})
        assert abs(record['E']-record['kl_E'])<.0001
        assert abs(record['margin']-record['margin_E'])<.001
        y=np.asarray(r['log'])
        for a,key in ((0,'pi_TV'),(1,'alpha_change')):
            record[key+'_H']=float(y[0::2,a].mean());record[key+'_L']=float(y[1::2,a].mean())
        rows.append(record)
    data=pd.DataFrame(rows);data.to_csv(R/(name+'_metrics.csv'),index=False)
    summary={'sha':sha(R/(name+'.json')),'model':env['name'],'pair':env['rules']['pairs']['proposed'],'n':len(data),'subsets':{}}
    for label,frame in groups(data):
        summary['subsets'][label]={c:ci(by_source(frame,c)) for c in frame if c not in ['image','dataset','qid']}
        print(name,label,{k:round(summary['subsets'][label][k][0],3) for k in ['E','C','F','kl_d_high','kl_d_med','kl_pi_med','kl_mass_med','margin_E','scale_term']})
    (R/(name+'_summary.json')).write_text(json.dumps(summary,indent=1)+'\n')
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name.startswith('Patch'):patch(name)
        else:task(name)
