"""Exploratory group differences. No model-forced matching or selection on observed task outcomes."""
from evaluate8 import *
def run():
    f=pd.read_csv(R/'Scene_all.csv')
    d=json.loads((P/'OCRpair/alignment.local').read_bytes())['rows']
    meta=pd.DataFrame([dict(index=q['index'],sha=q['sha'],dist=q['distance'],overlap=float(q['iou']>0),
        logmin=np.log(min(q['areas'])),logmax=np.log(max(q['areas'])),votes=np.mean(q['votes']),
        cue=int(any(q['own_cue'])or any(q['other_cue'])),short=int(any(q['one_char']))if isinstance(q['one_char'],list)else int(q['one_char']),
        aspect=np.abs(np.log(q['wh'][0]/q['wh'][1])))for q in d]).set_index('index')
    s=f[f.same==0].groupby(['index','arm'])[['u','u_reset','first','own','reset']].mean()
    geo=f[f.same==0].groupby('index').distance.mean()
    assert np.allclose(meta.loc[geo.index].dist,geo.values)
    md=meta.loc[geo.index].copy()
    md['far']=(geo>=.3).astype(int)
    assert len(md)==81 and md.far.sum()==40
    a=pd.concat([pd.read_csv(R/('Scene'+k+'_boxes.csv'))for k in 'BN']).groupby('index').effect.mean()
    md['D']=a.loc[md.index]
    for k in ['clean58','strict45']:
        sel=pd.read_csv(P/'OCRpair'/(k+'.csv'));md[k]=md.index.isin(sel['index'])
    g=s.u.unstack()
    for k in g:md[k]=g[k]
    md.to_csv(R/'ocr_distance_data.csv')
    out=[]
    for name,mask in [('primary',np.ones(len(md),bool)),('nonoverlap',md.overlap==0),('clean',md.clean58),('strict',md.strict45)]:
        m=md.loc[mask];far=m.far==1
        rng=np.random.default_rng(8122801)
        i=rng.integers(0,far.sum(),(50000,far.sum()))
        j=rng.integers(0,(~far).sum(),(50000,(~far).sum()))
        for metric in ['u','u_reset','first','own']:
            base=s[metric].unstack().loc[m.index]
            for a,b in [('qcredit','cal'),('joint_rate','lowcal'),('joint_rate','u22'),('qcredit','qu33'),('full','blind'),('cal','lowcal'),('D','zero')]:
                delta=m.D if a=='D'else base[a]-base[b]
                p=delta.loc[far].values;t=delta.loc[~far].values
                boot=p[i].mean(1)-t[j].mean(1)
                lo,hi,ll,hh=np.quantile(boot,[.025,.975,.025/7,1-.025/7])
                X=m[['logmin','logmax','votes','cue','short','aspect']].to_numpy(float)
                X=np.column_stack((np.ones(len(X)),far.values.astype(float),X-X.mean(0)))
                pinv=np.linalg.pinv(X);fit=pinv@delta.values
                residual=delta.values-X@fit;h=(X*pinv.T).sum(1)
                se=float(np.linalg.norm(pinv[1]*residual/np.maximum(1.e-8,1-h)))
                out.append(dict(group=name,metric=metric,a=a,b=b,n=len(m),n_far=len(p),n_near=len(t),
                  far=p.mean(),near=t.mean(),gap=p.mean()-t.mean(),lo=lo,hi=hi,family_lo=ll,family_hi=hh,
                  adjusted=fit[1],adjusted_lo=fit[1]-1.96*se,adjusted_hi=fit[1]+1.96*se))
    r=pd.DataFrame(out);r.to_csv(R/'ocr_distance.csv',index=False)
    print(r.query("group=='primary'and metric=='u'")[['a','b','near','far','gap','lo','hi','family_lo','family_hi','adjusted','adjusted_lo','adjusted_hi']].round(2).to_string(index=False))
if __name__=='__main__':run()