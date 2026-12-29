"""Independent post-run comparison from frozen decisions and scored per-page records; no tuning."""
from offline10 import *
import pandas as pd,itertools
def run(root):
    d=Path(root);p=d/'recheck';p.mkdir()
    tab=pd.read_csv(d/'b_quality.csv');tt=pd.read_csv(d/'b_judgements.csv')
    q=pd.read_csv(d/'predict/b3_summary.csv')
    stamps=rd('results/Audit10/runs.json')
    clocks={job['job']:(job['start'],job['stop'])for job in stamps}
    prec=[];ins=[];qwen=[];re=[];allpred={};dispatch=[];temperature=[]
    for item in rd('predictions.lock.json')['deploy']:
        folder=Path(item['folder']);tag=item['tag'];b=float(item['budget']);co=item['codec']
        job=('LiveRT'+tag+('a'if tag=='M'else'')) if co=='rtn' else ('DeployB'if tag=='B'else 'Live'+tag)
        assert datetime_utc(item['pool_time']) < datetime_utc(clocks[job][0])
        if job=='LiveRTMa':assert datetime_utc(item['pool_time'])<datetime_utc(clocks['LiveRTMb'][0])
        inputs=tab[(tab.codec==co)&(tab.model==tag)&(tab.rate==b)]
        Y=inputs.pivot(index='j',columns='key',values='U').loc[list(range(48))]
        assert np.isfinite(Y.values).all()
        record=rd(folder/'predictions.lock.json');plan=record['plan']
        l,r=plan['meta']['rules'];keys=[]
        arrays=[];choices=[]
        for i,c in enumerate(plan['pairs']):
            z=record['predictions'][c['id']]
            a,h=c['a'],c['b']
            assert not c['old_pair']
            def val(g,pair):return Y[pair+'_'+g].values
            v1=val(l,h)-val(l,a);v2=val(r,h)-val(r,a)
            alpha=z['alpha'];mse=z['mse']
            chosen=alpha[r]['choice'];ori=alpha[l]['choice']
            price=val(r,chosen)-val(r,ori);price_l=val(l,chosen)-val(l,ori)
            diff=val(r,chosen)-val(r,mse[r]['choice'])
            assert (chosen in [a,h])and (ori in [a,h])
            if chosen!=ori:assert alpha[r]['sign']!=0 or alpha[l]['sign']!=0
            prec.append(dict(model=tag,codec=co,budget=b,n=i,id=c['id'],changed=','.join(map(str,c['changed'])),LS=ori,IP=chosen,
                switch=chosen!=ori,same_as_mse=chosen==mse[r]['choice'],pred=alpha['I'],truth=(v1-v2).mean(),IP_value=price.mean(),LS_value=price_l.mean(),
                IP_DEV1=price[24:].mean(),IP_DEV2=price[:24].mean(),gain_vs_mse=diff.mean()))
            arrays.append(v1-v2);keys.append([alpha['I'],mse['I']]);choices.append([price,price_l,diff])
        x=np.stack(arrays);k=np.array(keys);vs=np.array(choices).mean(0)
        weights=np.random.default_rng(6122811).integers(48,size=(50000,48))
        truth=np.empty((50001,len(x)));truth[0]=x.mean(1)
        for j,v in enumerate(x):truth[1:,j]=v[weights].mean(1)
        sign=lambda v:np.where(abs(v)<=1.e-10,0.,np.sign(v))
        scores=(1+sign(truth[...,None])*sign(k)[None])*.5
        allpred[tag,co,b]=scores.mean(1)
        for j,z0 in enumerate(vs):
            name=['switch','LS_switch','P_U'][j]
            ins.append(dict(tag=tag,codec=co,rate=b,metric=name,**boot(z0)))
        if tag=='Q'and b==1.25:
            v=vs[0];nz=v[np.abs(v)>1.e-10]
            pval=float(np.mean([abs(nz@np.array(side))>=abs(nz.sum())-1.e-9 for side in itertools.product([-1,1],repeat=len(nz))]))
            for key,values in [('switch',vs[0]),('deployed_LS',vs[1]),('difference',vs[0]-vs[1]),('P_U',vs[2])]:
                qwen.append(dict(contrast=key,p_signflip=pval if key=='switch'else None,**boot(values)))
            records(p,'Q_switch_parents',[dict(j=i,page=W['dev'][i]['i'],U=v0,deploy_LS=vs[1,i],P_U=vs[2,i])for i,v0 in enumerate(v)])
        sd=q.query('codec==@co and tag==@tag and rate==@b and group=="DEV" and metric=="mse"')
        for name,value in [('alpha_minus_accuracy',scores[0,:,0].mean()-scores[0,:,1].mean()),('alpha_minus_U',vs[2].mean())]:
            assert abs(sd[sd.endpoint==name].value.iloc[0]-value)<1.e-9
        vals=tt[(tt.model==tag)&(tt.rate==b)&(tt.codec==co)&(tt.condition=='CF')]
        if len(vals)==48:
            for name in ['du','solo_du']:
                assert vals[name].notna().all()
                dispatch.append(dict(tag=tag,codec=co,rate=b,form=name,**boot(vals[name].values)))
    for b in [1.25,1.5]:
        a=np.mean([allpred[tag,'rot',b]for tag in 'BENM'],0);v=(a[:,0]-a[:,1])
        vals=np.quantile(v[1:],[.025,.975,.025/4,1-.025/4])
        re.append(dict(rate=b,alpha=a[0,0],mse=a[0,1],diff=v[0],lo=vals[0],hi=vals[1],lower=vals[2],upper=vals[3]))
        for name in ['du','solo_du']:
            xx=tt.query("codec=='rot'and rate==@b and model!='Q' and condition=='CF'").pivot(index='j',columns='model',values=name)
            assert xx.shape==(48,4)and np.isfinite(xx.values).all()
            dispatch.append(dict(tag='Gemma4models',codec='rot',rate=b,form=name,**boot(xx.mean(1).values)))
    for k,rows in zip(('locked_pairs','values','q_switch','accuracy','L_sensitivity'),(prec,ins,qwen,re,dispatch)):records(p,k,rows)
    print(qwen);print(re)
def datetime_utc(t):
    from datetime import datetime
    return datetime.fromisoformat(t).timestamp()
if __name__=='__main__':run(sys.argv[1])