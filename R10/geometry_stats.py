"""T1–T3: no task labels. Per head/position, page, source, and complete group diagnostics."""
from base10 import *
import pandas as pd,numpy as np
from pathlib import Path
ROOT=P/'results'
def sign(x):return np.where(x>1e-4,1,np.where(x< -1e-4,-1,0))
def calc(tab):
    z=tab.copy()
    z['d2err']=z.rem.abs();z['near']=(sign(z.delta)==0).astype(float)
    z['positive']=(sign(z.delta)>0).astype(float)
    z['negative']=(sign(z.delta)<0).astype(float)
    z['d2_miss']=np.where(sign(z.delta)==0,np.nan,(sign(z.d2)!=sign(z.delta)).astype(float))
    z['cov_err']=(z.S-((z.gamma-1)*z.xbar+z['cov'])).abs()
    z['identity']=(z.delta-z.S-z.O-z.rest-z.gap).abs()
    z['rest_abs']=z.rest.abs()
    assert z.identity.max()<1e-8 and z.cov_err.max()<1.e-7 and np.isfinite(z.delta).all()
    z['root_abs']=np.where(z.root_ok>0,z.root_real.abs(),np.nan)
    z['ideal_abs']=np.where(z.root_ok>0,z.root_res.abs(),np.nan)
    pair=['j','turn','arm','reader','head','pos']
    d=z.pivot(index=pair,columns='rule',values='delta')
    a,b=map(sign,[d.LS,d.IP]);d['type']=np.select([a*b<0,(a>0)&(b>0),(a<0)&(b<0)],['opposite','both_pos','both_neg'],'near')
    d['delta_pair']=d.IP-d.LS
    z=z.merge(d[['type','delta_pair']].reset_index(),on=pair,validate='many_to_one')
    assert (z.loc[z.rule=='IP','delta_pair']-z.loc[z.rule=='IP','delta_ls']).abs().max()<1.e-8
    z['reversal']=((z.rule=='LS')&(z.positive>0))|((z.rule=='IP')&(z.negative>0))
    return z
def agg(df,group,vals):
    # First one mean per reader in the same parent (equal effective T in a given parent)
    cols=group+['j'];lev=cols+([v for v in ['reader']if v not in cols])
    return df.groupby(lev,dropna=False)[vals].mean().groupby(cols).mean().groupby(group).mean().reset_index()
def main(out,models='BENM'):
    d=Path(out);d.mkdir()
    sums=[];bins=[];cells=[];heads=[];cases=[];qcases=[];roots=[];contrasts=[]
    for tag in models:
        folder=ROOT/('Cal'+tag);lock=rd(folder/'cal.lock.json')
        assert lock['protocol']==digest('protocol.lock.json')
        for ss,src,num in [('cal',folder,12),('dev',ROOT/('Second'+tag),48)]:
            pack=[]
            for j in range(num):
                u=rd(src/f'i{j:04d}.json');assert u['src']==W[ss][j]['src']
                tmp=pd.DataFrame(u['metrics']);tmp['j']=j
                tmp['subset']='CAL12'if ss=='cal'else W['dev'][j]['group']
                pack.append(tmp)
            v=calc(pd.concat(pack,ignore_index=True));v['model']=tag
            if ss=='cal':v['arm']=v.arm+'_J'
            v[['rate','layout']]=v.arm.str.split('_',expand=True)
            v['bin']='NA'
            for rate in lock['cuts']:
                lo,hi=lock['cuts'][rate] if lock['cuts'][rate]else(0.,0.)
                if hi<=lo:continue
                idx=v.rate==rate;v.loc[idx,'bin']=np.where(v.loc[idx,'h']<lo,'low',np.where(v.loc[idx,'h']>hi,'high','middle'))
            keys=['model','subset','rate','layout','rule','bit']
            v['abs_root']=v.root_real.abs()
            vals=['h','delta','mu','gap','S','O','rest','rest_abs','var','d2','rem','d2err','d2_miss','positive','negative','near',
                  'alpha','qmass','delta_ls','gamma','stored_gamma','cov','uniform','identity','root_ok','root_abs','ideal_abs']
            sums.append(agg(v,keys,vals))
            bins.append(agg(v,keys+['bin'],vals))
            cells.append(v.groupby(keys+['j','turn','reader','source','bin'])[vals].mean().reset_index())
            head=v.groupby(keys+['reader','source','head']).agg(n=('delta','size'),delta=('delta','mean'),pos=('positive','mean'),neg=('negative','mean'),
                  near=('near','mean'),gap=('gap','mean'),S=('S','mean'),O=('O','mean'),residual=('rest','mean')).reset_index()
            heads.append(head)
            for params,y in v.groupby(keys):
                qcases.append(dict(**dict(zip(keys,params)),n=len(y),pages=y.j.nunique(),d2_miss=y.d2_miss.mean(),
                    **{name+str(q):float(y[name].quantile(q))for name in ['d2err','delta','rest_abs']for q in (.05,.50,.95,.99)},
                    identity=y.identity.max(),gapmin=y.gap.min(),root_rms=np.sqrt((y.root_abs**2).mean()),ideal_max=y.ideal_abs.max(),
                    LS_IP_flip=(y.type=='opposite').mean(),both_negative=(y.type=='both_neg').mean(),both_positive=(y.type=='both_pos').mean(),
                    any_near=(y.type=='near').mean(),empirical_root=y.root_ok.mean(),empty=0))
            for params,y in v[v.reversal].groupby(keys):
                cases.append(y.assign(value=y.delta.abs()).nlargest(2,'value').drop(columns='value'))
            for params,y in v[v.rule=='LS'].groupby(keys[:4]):
                roots.append(dict(**dict(zip(keys[:4],params)),n=len(y),**{a:int((y.type==a).sum())for a in ['opposite','both_pos','both_neg','near']},
                           nroot=int(y.root_ok.sum()),two=int((y.nroots==2).sum()),ideal_error=y.ideal_abs.max(),actual_median=y.root_abs.median(),
                           actual95=y.root_abs.quantile(.95),actual99=y.root_abs.quantile(.99)))
            sharp=v[(v.bit==1)&(v.layout=='J')&v.rule.isin(['IP','LS'])&v.bin.isin(['high','low'])]
            for (rate,k),z in sharp.groupby(['rate','rule']):
                for sub in (['CAL12'] if ss=='cal' else ['DEV','DEV1','DEV2']):
                    w=z if sub=='DEV'else z[z.subset==sub]
                    if not len(w):continue
                    xv=w.groupby(['bin','j','reader'])[vals].mean().groupby(['bin','j']).mean()
                    r=dict(model=tag,rate=rate,subset=sub,rule=k,n=len(w))
                    for b in ['high','low']:
                        h=w[w.bin==b];r['count_'+b]=len(h);r['pages_'+b]=h.j.nunique()
                        if len(h):
                            for n in vals:r[b+'_'+n]=xv.loc[b][n].mean()
                    r['prediction']=('high_minus_low_delta'if k=='LS'else'high_minus_low_pos')
                    col='delta'if k=='LS'else'positive'
                    if min(r['pages_high'],r['pages_low']):
                        r['diff']=r['high_'+col]-r['low_'+col]
                        q=(xv.loc['high'][col]-xv.loc['low'][col]).dropna()
                        r.update(common_n=len(q),paired_diff=q.mean())
                    contrasts.append(r)
    for n,g in [('summary',sums),('sharp_bins',bins),('by_page',cells),('heads',heads),('counterexamples',cases)]:
        if g:pd.concat(g,ignore_index=True).to_csv(d/(n+'.csv'),index=False)
    for n,u in [('quantiles',qcases),('roots',roots),('sharp_test',contrasts)]:
        pd.DataFrame(u).to_csv(d/(n+'.csv'),index=False)
    print(len(sums),len(qcases),len(roots),len(contrasts))
if __name__=='__main__':main(*sys.argv[1:])