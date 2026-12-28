"""Audit isolated matched-precision and hidden-state results, plus repeated controls."""
from outcomes import groups,by_source,answer
from probe_summary import R,P,ci,sha,j
import pandas as pd,numpy as np,json,sys
def common(name,df,out):
    assert df.qid.is_unique
    df.to_csv(R/(name+'_metrics.csv'),index=False)
    env=j(name)['env']
    sets={v.split(':')[0]:int(v.split(':')[1]) for v in env['sets']}
    assert sets==df.groupby('dataset').size().to_dict()
    record=dict(sha=sha(R/(name+'.json')),model=env['name'],subsets=out)
    (R/(name+'_summary.json')).write_text(json.dumps(record,indent=1)+'\n')
def flow(name):
    pack=j(name);env=pack['env'];rows=[];lay=[]
    for e in pack['items']:
        assert e['early_max']<1e-5
        row=dict(qid=e['qid'],image=e['src'],dataset=e['set'])
        for k in ('interaction','curvature','Bregman'):
            row[k]=np.mean(e[k])
        for d,s in e['terms'].items():
            for k,v in s.items():
                if k=='att_mlp_by_layer':
                    assert len(v)==env['L']
                    for i,(a,b) in enumerate(v):
                        lay.append(dict(**{k:row[k] for k in ('qid','image','dataset')},metric=d,layer=i,attention=a,mlp=b))
                    continue
                row[d+'_'+k]=np.mean(v)
            res=np.array(s['whole'])-s['norm']-np.array(s['residual'])
            assert np.max(np.abs(res-s['attention']-np.array(s['mlp'])))<0.002
            assert np.max(np.abs(res-s['at_B']-np.array(s['later'])))<0.002
            row[d+'_abs_resid']=np.abs(s['residual']).mean()
        assert abs(row['interaction']-row['curvature']-row['Bregman']-row['aligned_whole'])<.002
        row['F']=row['interaction']-row['curvature']
        rows.append(row)
    f=pd.DataFrame(rows);out={}
    pd.DataFrame(lay).to_csv(R/(name+'_layers.csv'),index=False)
    for key,v in f.groupby('dataset'):
        out[key]={m:ci(by_source(v,m)) for m in v if m not in ['image','dataset','qid']}
        print(name,key,'E,C,Breg,F-drift,att,mlp,norm,resid,at_B,later',*(round(out[key][m][0],3)for m in ['interaction','curvature','Bregman','aligned_whole','aligned_attention','aligned_mlp','aligned_norm','aligned_abs_resid','aligned_at_B','aligned_later']))
    common(name,f,out)
def precision(name):
    pack=j(name);env=pack['env'];n=env['L'];rows=[]
    err=np.array(env['errors']);assert err.shape==(12,n,2)
    assign=np.asarray(env['assignment'])
    assert np.array_equal(assign[:,0]==3,np.argmin(err.mean(0),1)==0)
    assert np.all(assign.sum(1)==5)
    for e in pack['items']:
        row=dict(qid=e['qid'],image=e['src'],dataset=e['dataset'],ordinal=e['ordinal'],first_same=int(e['first']))
        assert e['duplicate'] and e['output']['all22']==e['output']['copy']
        for k,t in e['output'].items():
            if k!='copy':
                row[k]=answer(e['qid'],t['text'])[0]*100
                row['trunc_'+k]=int(not t['eos'])
        rows.append(row)
    f=pd.DataFrame(rows);out={}
    for label,v in groups(f):
        d=dict(n=len(v),same=int(v.first_same.sum()),K3layers=int((assign[:,0]==3).sum()),L=n)
        for m in ['bf','all22','K3','V3','adaptive','reverse','all33']:
            d[m]=round(float(v[m].mean()),5)
            d['trunc_'+m]=int(v['trunc_'+m].sum())
        for i,k in [('adaptive','K3'),('adaptive','V3'),('adaptive','reverse'),('K3','V3'),('K3','all22'),('V3','all22'),('all33','all22')]:
            d[i+'-'+k]=ci((v[i]-v[k]).groupby(v.image).mean().values)
        print(name,label,d['K3layers'],'/',n,*(round(d[m],2) for m in ['bf','all22','K3','V3','adaptive','reverse','all33']))
        out[label]=d
    common(name,f,out)
def pool():
    for prefix in ('Flow','Precision'):
        rows=[]
        for f in sorted(R.glob(prefix+'?_summary.json')):
            for key,v in json.loads(f.read_bytes())['subsets'].items():
                h=dict(tag=f.stem[len(prefix)],task=key)
                for m,c in v.items():
                    if type(c)==list:h[m],h[m+'_lo'],h[m+'_hi']=c
                    else:h[m]=c
                rows.append(h)
        if rows:pd.DataFrame(rows).to_csv(R/(prefix.lower()+'.csv'),index=False)
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x.startswith('Flow'):flow(x)
        elif x.startswith('Precision'):precision(x)
        else:raise ValueError(x)
    pool()