"""Old development data only. No model, answers, prompts, source images or network at decision time.
The decision module consumes aggregate calibration measurements, returning one schedule per protocol.
Transfer experiments deliberately contain no sample or target argument to fit().
"""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"结果"
ARCHIVE=HERE.parent/"尾层交互独立核查"/"onebatch_items.csv"
INPUTS={}
SEED=20261227
INDEX=["page","sample"]
NBOOT=10000
SETS={
 "Doc-A":("X1","W1","Md",32,32),
 "Doc-B":("X2","W2","Me",27,27),
 "Text":("X3","W3","Mt",48,96),
}
X={"10":(20,21,22,23),"01":(24,25,26,27),"even":(20,22,24,26),"odd":(21,23,25,27),
   "abba":(20,23,24,27),"baab":(21,22,25,26)}
W={"front":(15,16,17,18),"middle":(19,20,21,22),"tail":(24,25,26,27),
   "step":(15,18,21,24),"every":(20,22,24,26),"odd":(21,23,25,27)}
X4=list(X)
W4=list(W)
W8=['front8','tail8','step8']
LAYER_PROXY=['mass','detail','relative_d_last','maxprob_last']


def hash_file(p):
    return sha256(p.read_bytes()).hexdigest()


def load():
    # Never glob the results folder. Only these explicit earlier jobs are eligible.
    records=pd.read_csv(ARCHIVE,usecols=["dataset","page","sample"],dtype=str)
    INPUTS[str(ARCHIVE.name)]=hash_file(ARCHIVE)
    packed={}
    for domain,(xn,wn,mn,npage,nquestion) in SETS.items():
        ids=records[records.dataset==domain].set_index(INDEX).sort_index().index
        assert len(ids)==nquestion and len(set(ids.get_level_values("page")))==npage
        assert not ids.has_duplicates
        bundle={}; meta=[]
        for key,name in [('X',xn),('W',wn),('M',mn)]:
            fp=SRC/f"{name}.csv"
            jp=SRC/f"{name}.json"
            j=json.loads(jp.read_text(encoding='utf8'))
            INPUTS[jp.name]=hash_file(jp); INPUTS[fp.name]=hash_file(fp)
            assert j['pages']==npage and j['queries']==nquestion
            f=pd.read_csv(fp,dtype={'page':str,'sample':str,'policy':str})
            assert set(zip(f.page,f['sample']))==set(ids)
            assert not f.duplicated(INDEX+["policy"]).any()
            assert f.score.between(0,1).all()
            meta.append({str(a['id']):(a['N'],a['B'],a['sha'],a['bytes']) for a in j["files"]})
            assert set(meta[-1])==set(ids.get_level_values('page'))
            def wide(k):
                z=f.pivot(index=INDEX,columns='policy',values=k).sort_index()
                assert z.index.equals(ids) and not z.isna().any().any()
                return z
            scores=wide('score')
            hs=wide('sha')
            repeat={'X':('11','copy'),'W':('front','copy'),'M':('ref','repeat')}[key]
            a,b=repeat
            assert scores[a].equals(scores[b]) and hs[a].equals(hs[b])
            if key=='W':
                reads=wide("reads")
                assert reads.nunique(axis=1).eq(1).all()
                assert all(reads.iloc[i,0]==8*meta[-1][p][0]+20*meta[-1][p][1] for i,(p,_) in enumerate(ids))
            if key=='X':
                bundle["controls"]=pd.DataFrame({'N':wide('N')['11'],'n_out':wide('tokens')['11'],
                                                 'ref_eos':wide('eos')['11']})
            bundle[key]=scores
        assert meta[0]==meta[1]==meta[2]
        # This is a different physical codec and is used only for its own paired controls.
        lp_name={'Doc-A':'LP1','Doc-B':'LP2','Text':'LP3'}[domain]
        fp=SRC/(lp_name+'.csv');jp=SRC/(lp_name+'.json')
        INPUTS[fp.name]=hash_file(fp); INPUTS[jp.name]=hash_file(jp)
        lmeta=json.loads(jp.read_text(encoding="utf8"))
        assert lmeta['pages']==npage and lmeta['queries']==nquestion
        assert lmeta['files'][0]['cost']['twelve']['checked'] is True
        paid={}
        uncompressed={}
        for rec in lmeta['files']:
            n=int(rec['N']); spec=rec['cost']['twelve']
            assert 'checked' not in spec or spec['checked'] is True
            assert spec['counts']==[(n+15)//16]*12+[n]*16
            assert n==meta[0][str(rec['id'])][0]
            paid[str(rec['id'])]=spec['bytes']
            uncompressed[str(rec['id'])]=(n+spec['S'])*2*28*4*128*2
        bundle['controls']['file_bytes']=[paid[d] for d,_ in ids]
        bundle['controls']['full_bytes']=[uncompressed[d] for d,_ in ids]
        lp=pd.read_csv(fp,dtype={'page':str,'sample':str,'policy':str})
        assert set(zip(lp.page,lp['sample']))==set(ids)
        lp=lp[lp.policy.isin(['twelve-route','twelve-all','twelve-fixed','twelve-no_bias'])]
        ls=lp.pivot(index=INDEX,columns='policy',values='score').sort_index()
        lr=lp.pivot(index=INDEX,columns='policy',values='reads').sort_index()
        assert lr['twelve-route'].equals(lr['twelve-fixed'])
        assert ls.index.equals(ids) and ls.shape==(nquestion,4) and np.isfinite(ls.to_numpy()).all()
        bundle['LP']=ls
        fp=SRC/(mn+'_layers.csv')
        INPUTS[fp.name]=hash_file(fp)
        h=pd.read_csv(fp,dtype={'q':str})
        assert set(h.q)==set(ids.get_level_values('sample'))
        for feature in LAYER_PROXY:
            values=h.pivot(index='q',columns='layer',values=feature)
            assert set(values)==set(range(28))
            z=values.loc[ids.get_level_values('sample')].copy()
            z.index=ids
            assert np.isfinite(z.to_numpy()).all()
            bundle['L_'+feature]=z
        bfp=SRC/(mn+'_blocks.csv')
        INPUTS[bfp.name]=hash_file(bfp)
        h=pd.read_csv(bfp,dtype={'q':str,'id':str})
        assert set(zip(h.id,h.q))==set(ids)
        kl=h.pivot(index='q',columns='start',values='skip_kl').loc[ids.get_level_values('sample')]
        kl.index=ids
        assert list(kl)==list(range(0,28,4))
        bundle['KL']=kl
        assert all(len(set(z.index.get_level_values('page')))==npage for z in bundle.values())
        packed[domain]=bundle
    for a,b in [('Doc-A','Doc-B'),('Doc-A','Text'),('Doc-B','Text')]:
        assert not set(packed[a]['X'].index.get_level_values('page'))&set(packed[b]['X'].index.get_level_values('page'))
    return packed


def ci(s):
    g=s.groupby(level='page').mean()
    if all(str(k).isdigit() for k in g.index):g=g.reindex(sorted(g.index,key=int))
    if all(str(i).isdigit() for i in g.index): g=g.reindex(sorted(g.index,key=int))
    v=g.to_numpy(dtype=float)
    assert np.isfinite(v).all()
    draws=np.random.default_rng(SEED).integers(0,len(g),size=(NBOOT,len(g)))
    lo,hi=np.quantile(v[draws].mean(axis=1),(.025,.975))*100
    return dict(mean_pp=round(v.mean()*100,5),lo=round(lo,5),hi=round(hi,5),
                pages=len(v),questions=len(s),positive=int((s>1e-8).sum()),negative=int((s< -1e-8).sum()))


def at_budget(v,sets):
    # Only compare schedules present in the old runs. Deterministic tie-break in declaration order.
    return max(sets,key=lambda policy:round(float(v[list(sets[policy])].sum()),12))


def fit(train):
    """Calibration-only. Returns static schedules, no features or labels from the deployed image."""
    x=train['X'].groupby(level='page').mean().mean()
    w=train['W'].groupby(level='page').mean().mean()
    m=train['M'].groupby(level='page').mean().mean()
    layers={name:train['L_'+name].groupby(level='page').mean().mean().to_numpy() for name in LAYER_PROXY}
    layers['block_damage']=np.repeat([m.ref-m[f'skip{j}'] for j in range(7)],4)
    layers['block_kl']=np.repeat(train['KL'].groupby(level='page').mean().mean().to_numpy(),4)
    xh={k:at_budget(v,X) for k,v in layers.items()}
    wh={k:at_budget(v,W) for k,v in layers.items()}

    # Three mutually orthogonal complementary design pairs; their average must be the same
    # for *any* additive layer model. Pair differences span the fitted additive prediction.
    design=np.array([[1. if j in X[n] else -1. for j in range(20,28)] for n in X4])
    assert np.array_equal(design[1::2],-design[::2])
    assert np.array_equal(design[::2]@design[::2].T,np.eye(3)*8)
    vals=x[X4].to_numpy()
    mu=vals.reshape(3,2).mean(axis=1)
    offsets=vals-np.repeat(mu,2)
    additive=vals.mean()+offsets
    B=np.c_[np.ones(len(design)),design]
    assert np.allclose(B@np.linalg.lstsq(B,vals,rcond=None)[0],additive)
    balanced=mu[1:].mean()-mu[0]
    with_interaction=additive+balanced*np.array([0.,0.,1.,1.,1.,1.])
    xh.update(additive_ols=X4[int(np.argmax(additive))],one_interaction=X4[int(np.argmax(with_interaction))],
              empirical_train=X4[int(np.argmax(vals))])
    wh.update(empirical_train=w[W4].idxmax())
    # Two disjoint pairs with observed unions under exactly the same W protocol.
    learned={'X4':xh,'W4':wh,
             'W8':{'additive_union':'front8' if w.front+w.middle>=w.every+w.odd else 'tail8',
                   'interaction_union':w[['front8','tail8']].idxmax(),'empirical_train':w[W8].idxmax()},
             'P4':{'phase_free':'p10' if x.p10+x.d10>=x.p01+x.d01 else 'p01',
                   'phase_conditioned':x[['p10','p01']].idxmax()},
             'D4':{'phase_free':'d10' if x.p10+x.d10>=x.p01+x.d01 else 'd01',
                   'phase_conditioned':x[['d10','d01']].idxmax()}}
    return learned


def contrast(test):
    x,w=test['X'],test['W']
    lp=test['LP']
    bal=(x.even+x.odd+x.abba+x.baab)/4
    cont=(x['10']+x['01'])/2
    g=(x.even+x.odd)/2-cont
    h=(x.abba+x.baab)/2-cont
    cols={'G':bal-cont,'G_even_odd':g,'G_abba_baab':h,'orientation':g-h,
          'prefill_late_minus_early':x.p01-x.p10, 'decode_early_minus_late':x.d10-x.d01,
          'phase_gap':x.p01-x.p10+x.d10-x.d01,
          'W_early':w.front+w.middle-w.anchor-w.front8,'W_late':w.every+w.odd-w.anchor-w.tail8,
          'W_step8_front8':w.step8-w.front8, 'W_step8_tail8':w.step8-w.tail8,
          'W_step8_open':w.step8-w.open,'W_every_middle':w.every-w.middle,
          'W_every_front':w.every-w.front,'W_middle_front':w.middle-w.front,
          'W_every_odd':w.every-w.odd}
    cols["W_interaction_gap"]=cols["W_late"]-cols["W_early"]
    for name in ('twelve-all','twelve-fixed','twelve-no_bias'):
        cols["lp_route_vs_"+name]=lp["twelve-route"]-lp[name]
    return pd.DataFrame(cols)


def stack(db,groups):
    return {k:pd.concat([db[g][k] for g in groups]) for k in db['Doc-A']}


def main():
    db=load()
    tasks={'Doc-A':['Doc-A'],'Doc-B':['Doc-B'],'Doc':['Doc-A','Doc-B'],'Text':['Text']}
    families={'X4':('X',X4),'W4':('W',W4),'W8':('W',W8),'P4':('X',['p10','p01']),'D4':('X',['d10','d01'])}
    out={'inputs':INPUTS,'seed':SEED,'nboot':NBOOT,'versions':{'numpy':np.__version__,'pandas':pd.__version__},
         'domain':{},'transfer':{},'observed_length_descriptive_only':{}}
    records=[]
    for t,ds in tasks.items():
        data=stack(db,ds)
        measures=contrast(data)
        bounds={}
        for k,(group,arms) in families.items():
            x=data[group][arms]
            best=x.mean().idxmax()
            bounds[k]={'fixed_mean':(100*x.mean()).round(5).to_dict(),'observed_best_fixed':best,
                       'oracle_minus_best':ci(x.max(axis=1)-x[best])}
        out['domain'][t]={'effects':{k:ci(v) for k,v in measures.items()},'bounds':bounds,
                          'n_range':[int(data['controls'].N.min()),int(data['controls'].N.max())],
                          'calibration_choices':fit(data)}
        files=data['controls'].groupby(level='page').first()
        ratio=100*files.file_bytes/files.full_bytes
        out['domain'][t]['LP_file_fraction_pct']={
            'pooled':float(100*files.file_bytes.sum()/files.full_bytes.sum()),
            'range':[float(ratio.min()),float(ratio.max())],
            'quality':(data['LP'].mean()*100).to_dict()}
        if t in ('Doc','Text'):
            x=data['X']
            n=data['controls'].n_out
            out['observed_length_descriptive_only'][t]={}
            for label,bucket in [('one',n==1),('two_three',n.between(2,3)),('at_least_four',n>=4)]:
                group=x[bucket]
                out['observed_length_descriptive_only'][t][label]=dict(n=len(group),pages=group.index.get_level_values('page').nunique(),
                    question_weighted_scores=(100*group[['11','p00','d00','p01','p10','d01','d10']].mean()).round(5).to_dict())
            raw=measures.copy();raw['domain']=t
            records.append(raw.reset_index())
    for train,test in [('Doc-A','Doc-B'),('Doc-B','Doc-A'),('Doc','Text'),('Text','Doc')]:
        a=stack(db,tasks[train]);b=stack(db,tasks[test])
        assert not set(a['X'].index.get_level_values('page'))&set(b['X'].index.get_level_values('page'))
        choice=fit(a)
        results={}
        for family,(group,arms) in families.items():
            ref={'X4':'additive_ols','W4':'block_damage','W8':'additive_union','P4':'phase_free','D4':'phase_free'}[family]
            results[family]={}
            for method,arm in choice[family].items():
                assert arm in arms
                score=b[group][arm]
                control=b[group][choice[family][ref]]
                results[family][method]=dict(arm=arm,score_pp=float(100*score.mean()),reference=ref,delta=ci(score-control))
        out['transfer'][train+' to '+test]=results
    # Data-derived, fixed dual-domain candidate for a *future* experiment.
    # This is an in-sample choice; no out-of-sample effectiveness claim.
    out['development_minimax']={}
    for family,(_,arms) in families.items():
        avg=pd.DataFrame({t:out['domain'][t]['bounds'][family]['fixed_mean'] for t in ('Doc','Text')})
        regret=avg.max()-avg
        worst=regret.max(axis=1)
        out['development_minimax'][family]=dict(choice=worst.idxmin(),worst_regret_pp=worst.to_dict())
    pd.concat(records,ignore_index=True).to_csv(HERE/'paired_contrasts.csv',index=False)
    (HERE/'decision_stats.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    for train,c in out['transfer'].items():
        print(train, {k:(v['one_interaction']['arm'],v['one_interaction']['delta']) if k=='X4' else v['empirical_train']['arm'] if 'empirical_train' in v else v['phase_conditioned']['arm'] for k,v in c.items()})
    for key in ('Doc','Text'):
        r=out['domain'][key]
        print(key,{k:r['effects'][k] for k in ('G','W_late','phase_gap')})

if __name__=='__main__':
    main()

