"""One entry point for all paired R4 comparisons. Each source page is the resampling unit."""
from rscore import *
import blocks as bs, selector
def avg(v,unit=1.):
    x=np.asarray(v,dtype=float)*unit
    idx=np.random.default_rng(20261228).integers(0,len(x),size=(10000,len(x)))
    return [float(z) for z in [x.mean(),*np.quantile(x[idx].mean(1),(.025,.975))]]
def save(tag,out):
    (P/(tag+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def part(tag,data,pairs):
    assert not data.duplicated(['arm','sample']).any()
    by={k:g for k,g in data.groupby('arm')}
    z=data.pivot(index=['page','sample'],columns='arm',values='score')
    assert not z.isna().any().any()
    z.to_csv(P/(tag+'_scores.csv'))
    out=dict(n=len(z),pages=len(z.groupby(level=0)),scores={},paired={})
    for k,g in by.items():
        row=dict(score=round(g.score.mean()*100,5),N=len(g),exact=None if g.exact.isna().all() else int(g.exact.sum()),trunc=int((~g.eos).sum()) if 'eos' in g else None)
        if 'address' in g and g.address.min()>0:
            row.update(payload_bytes_per_attention=float(g.address.mean()),mean_rows=float(g.reads.mean()))
        out['scores'][k]=row
    for a,b in pairs:
        if a in by and b in by:out['paired'][a+' vs '+b]=paired(by[a],by[b])
    save(tag,out)
    return out
def mix(tag,names,ref=None):
    df=load(*names)
    if ref:df=pd.concat((df,load(ref)),ignore_index=True)
    pairs=[('stripes-loc_route',k) for k in ['wide-loc_route','twelve_all','twelve_route','flat_nobias','bf16','stripes-tail_route','stripes-2_route','stripes-loc_all']]
    pairs.extend([('spaced-2_route','twelve_all'),('spaced-2_route','spaced-4_route'),('twelve_all','flat_nobias'),('spaced-4_route','front-4_route'),('middle-4_route','front-4_route')])
    record=part(tag,df,pairs);cost={}
    for n in names:
        for k in json.loads((P/(n+'.json')).read_bytes())['meta']:
            current=k['cost']
            raw=(k['N']+k['S'])*2048*28
            assert current['stripes-loc']['bytes']==current['wide-loc']['bytes']==current['stripes-tail']['bytes']
            for s,v in current.items():
                cost.setdefault(s,[]).append((v['bytes'],raw))
                if s!='full':assert v['bytes']<=current['twelve']['bytes']
    record['file']={}
    for k,y in cost.items():
        z=np.asarray(y);record['file'][k]=dict(fraction=float(z[:,0].sum()/z[:,1].sum()),bytes=float(z[:,0].mean()))
    save(tag,record)
    print(tag,record['paired']['stripes-loc_route vs wide-loc_route'])
def fit_scores():
    for tag,jobs,base in [('docfit',['FitScore32','FitPair32','FitAll27'],['LP1','LP2','Base32','Base27']),('textfit',['FitScore48'],['LP3'])]:
        d0=load(*jobs)
        ref=pd.concat([pd.read_csv(here.parent/'结果'/(n+'.csv'),dtype={'page':str,'sample':str}) for n in base])
        ref=ref[ref.policy=='twelve-all'].rename(columns={'policy':'arm'})
        frame=pd.concat([d0,ref],ignore_index=True)
        part(tag,frame,[(a,'twelve-all') for a in d0.arm.unique()])
def slope(tag,names):
    data=load(*names);cols=[]
    for arm in ['local','period','smoothfree','impact','localraw','all','stride','spread']:cols.append((arm,'same'))
    cols.append(('localraw','smoothfree'))
    return part(tag,data,cols)
def balanced(tag,names):
    data=load(*names)
    assert data[data.arm.isin(('abba','baab','first','last','even','odd','quarter'))].groupby('sample').reads.nunique().max()==1
    o=part(tag,data,[('quarter','full'),('even','first'),('odd','last')])
    u=data.pivot(index=['page','sample'],columns='arm',values='score')
    for p in ['','q']:
        y=u[[p+i for i in ('even','odd','abba','baab')]].mean(axis=1)-u[[p+i for i in ('first','last')]].mean(axis=1)
        o[p+'balanced_G']=avg(y.groupby(level=0).mean().values,100)
    save(tag,o)
def grad(name):
    return json.loads((P/(name+'.json')).read_bytes())['items']
def theory():
    bs.verify();rows=grad('CubeD');g=grad('GradD');other=grad('GRepeat')
    assert len(rows)==len(g)==len(other)==32
    assert all(x['teacher_top'][0][0]==v['teacher'][0] and x['history_match'] and x['history']==v['history']==o['history'] for x,v,o in zip(rows,g,other))
    x=bs.bits;sub=bs.slice4
    d=np.stack([np.mean(a['tables']['kl'],axis=0) for a in rows]);y=d.mean(0)
    cf=np.stack([np.mean(a['tables']['kl_high'],axis=0) for a in rows]).mean(0)
    diffs=np.stack([r['faces'] for r in rows]).mean(0)
    effects=diffs[:,0].reshape(21,32)
    assert np.allclose(diffs[:,0],diffs[:,1]+diffs[:,2],atol=.0001)
    gs=np.array([z['primary']['grad'] for z in g]);gg=gs.mean(0)
    gs2=np.array([z['primary']['grad'] for z in other])
    z=y[sub];P0=bs.constant;P1=bs.P1;P2=bs.P2;I=bs.I
    sse=np.linalg.norm((I-P0)@z)**2
    w=(I-P1)@(x[sub,5]*x[sub,6]);b=w@z/(w@w)
    measures=dict(best=int(sub[np.argmin(z)]),worst=float(z.max()),median=float(np.median(z)),energy=[float(np.linalg.norm(u@z)**2/sse) for u in [P1-P0,P2-P1,I-P2]],tail_share=float(np.linalg.norm(w*b)**2/np.linalg.norm((I-P1)@z)**2),
        tail_coeff=float(b),first_positive=int((effects>0).sum()),first_negative=int((effects<0).sum()),first_flip=int(np.sum((effects.min(1)<0)&(effects.max(1)>0))),qteacher_best=int(sub[np.argmin(cf[sub])]),
        first_abs_fwd=float(np.abs(diffs[:,1]).mean()),first_abs_curvature=float(np.abs(diffs[:,2]).mean()),first_abs_total=float(np.abs(diffs[:,0]).mean()),
        actual_21_minus_7=avg(d[:,21]-d[:,7]),pages_favor21=int((d[:,21]<d[:,7]).sum()),covered_tail=set(np.argsort(z)[-5:])==set(np.where((sub&96)==96)[0]),
        grad_max_difference=float(abs(gs-gs2).max()),gradient=gg.tolist(),repeat=gs2.mean(0).tolist(),grad_seconds=float(np.median([r['grad_seconds'] for r in g])))
    scores=dict(mean_grad=x[sub]@gg,high_grad=x[sub]@np.mean([r['diagnostic']['high']['grad'] for r in g],axis=0),low_grad=x[sub]@np.mean([r['diagnostic']['low']['grad'] for r in g],axis=0),
        main_8=bs.predict(bs.A1,sub,np.r_[0,bs.single])@y[np.r_[0,bs.single]],second_29=bs.predict(bs.A2,sub,np.r_[0,bs.single,bs.twos])@y[np.r_[0,bs.single,bs.twos]],
        oracle_main=P1@z,oracle_pair=P2@z,actual=z)
    for n in ('z1','z2'):scores[n]=np.mean([np.mean(r['tables'][n],0)[sub] for r in rows],0)
    fano=np.asarray([bs.predict(bs.A1,sub,list(c))@y[list(c)] for c in bs.designs])
    scores['fano_7']=bs.predict(bs.A1,sub,bs.default)@y[bs.default]
    measures['fano']={'best':int((fano.argmin(1)==z.argmin()).sum()),'systems':len(fano),'regret':float(np.mean(z[fano.argmin(1)]-min(z)))}
    measures['rules']={k:{'mask':int(sub[q.argmin()]),'kl':float(z[q.argmin()]),'rank':int(1+sum(z<z[q.argmin()])),'regret':float(z[q.argmin()]-min(z))} for k,q in scores.items()}
    fit=pd.DataFrame(dict(mask=sub,thin=[' '.join(map(str,selector.indices(v))) for v in sub],**scores))
    fit.sort_values('actual').to_csv(P/'equal_budget35.csv',index=False)
    measures['rules']['fiber']=int(min(selector.make(gs,3)['candidates'],key=lambda w:y[w]))
    actual_gaps=(y[sub]-x[sub]@gg)
    measures['remainder_span']=float(np.ptp(actual_gaps));measures['selection_margin']=float(np.diff(np.sort(gg))[2])
    print('energy',measures['energy'],'best',measures['best'],'chosen',measures['rules']['mean_grad']);save('math_summary',measures)
    measures={}
    for name,cal in [('GradD',None),('GRepeat',None),('G3cal','FC3'),('Q3math','FC3'),('GIM','FCI'),('GText',None)]:
        m=selector.apply(P/(name+'.json'),None if not cal else P/(cal+'.json'))
        measurements=grad(name)
        v=np.stack([q['primary']['grad'] for q in measurements])
        m['median_grad_ms']=1000*np.median([q['grad_seconds'] for q in measurements])
        ids=np.random.default_rng(20261228).integers(len(v),size=(10000,len(v)))
        for k,r in [('mean',v),('normalized',v/np.maximum(1e-9,(np.sort(v)[:,-m['k']:].sum(1)-np.sort(v)[:,:m['k']].sum(1))[:,None]))]:
            ms=(2**np.argsort(r[ids].mean(1),axis=1)[:,:m['k']]).sum(1)
            m[k+'_bootstrap_share']=float(np.mean(ms==m['plain' if k=='mean' else k]))
        measures[name]=m
    save('decisions',measures)
def transfer(n):
    data=load(n);arms=[q for q in data.arm.unique() if q not in ('manual','bf','copy')]
    o=part(n+'_out',data,[(a,'manual') for a in arms])
    x=json.loads((P/(n+'.json')).read_bytes())['readout']
    rr=[u for q in x for u in q['rows']]
    o['kl']={k:np.mean([u['kl'][k] for u in rr]) for k in rr[0]['kl']}
    o['stable']=sum(u['first_stable'] for u in rr)
    save(n+'_out',o);print(n,o['kl'])
if __name__=='__main__':
    fit_scores()
    mix('new32',['NewA','NewB'],'Nref');mix('new72',['ConfirmA','ConfirmB'],'Cref')
    for name,jobs in [('balance_doc',['BD','BE']),('balance_text',['BT'])]:balanced(name,jobs)
    for name,jobs in [('column_doc',['ColD','ColE']),('column_new',['ColN']),('column_text',['ColT'])]:slope(name,jobs)
    for name,job in [('doc','PhD'),('new','PhN'),('text','PhT')]:
        part('phase_'+name,load(job),[('BA',u) for u in ['AB','uniform','all','BAfix']])
    for name,seq in [('doc',['Dpilot','Epilot']),('text',['Tpilot'])]:
        part('pilot_'+name,load(*seq),[('quarter','full'),('spaced','front'),('qspaced','qfront')])
    theory()
    for j in ('T3Robust','TransferE','TransferI','CrossInfoA','CrossInfoB'):
        if (P/(j+'.csv')).exists():transfer(j)

    if (P/'CrossInfoB.csv').exists():
        part('info_cross',load('CrossInfoA','CrossInfoB'),[('center','manual'),('mask417','manual'),('center','mask417'),('high','bf')])
