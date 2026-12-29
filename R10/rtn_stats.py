"""Summarize RTN signed histograms using thresholds fixed from rotated J CAL12."""
from offline10 import *
import pandas as pd
def finish(dest,grade=None):
    d=Path(dest);d.mkdir(exist_ok=False,parents=True)
    head=[];coef=[];source=[];controls=[];raw=[]
    for tag in 'BM':
        folder=S/('RiskRTB2' if tag=='B'else'RiskRTM')
        r=rd(folder/'shift.lock.json');cuts=rd(S/f'Cal{tag}'/'cal.lock.json')['cuts']['1.5']
        orig=np.mean(r['means'],axis=0)
        assert np.allclose(orig,-np.array(r['shifts']),atol=1e-6)
        for b,v in enumerate(orig):
            coef.append(dict(tag=tag,b=b+1,estimate=v,shift32=r['shifts'][b],applied=r['applied_BF16'][b],fee=20))
        for j in range(12):
            t=rd(folder/f'shift{j:02d}.json')
            for row in t['records']:
                for key in ['delta','mu','gap','var','h']:
                    assert np.all(np.isfinite(row[key]))
                assert np.max(abs(np.array(row['delta'])-np.array(row['mu'])-np.array(row['gap'])))<1.e-8
            z=rd(folder/f'i{j:04d}.json')
            for k,a in z['columns'].items():
                source.append(dict(tag=tag,j=j,arm=k,**a))
        for j,meta in enumerate(W['dev']):
            z=rd(S/('LiveRT'+tag)/f'i{j:04d}.json')
            assert z['src']==meta['src']
            for u in z['diagnostic']:
                b=int(u['bit'])
                assert u['applied']==r['applied_BF16'][b-1]
                assert abs(u['delta']-u['mu']-u['gap'])<1.e-8
                h=u['h']
                raw.append(dict(tag=tag,j=j,group=meta['group'],sharp='high'if h>cuts[1]else'low'if h<cuts[0]else'mid',
                       pos_delta=int(u['delta']>1.e-4),neg_delta=int(u['delta']< -1.e-4),pos_after=int(u['shifted']>1.e-4),**u))
            for b,c in z['groups'].items():
                for k,o in c['unshifted'].items():
                    new=dict(first=o['zero'][0],own=o['zero'][1],kl=[0])
                    v=dict(tag=tag,j=j,b=b,arm=k,firstdiff=o['gap1'],seconddiff=o['gap2'],same=first_fork(o,new)['turn']=='none')
                    if grade:v.update(native=score(grade,o,z['qids'])['U'],zero=score(grade,new,z['qids'])['U'])
                    controls.append(v)
    df=pd.DataFrame(raw)
    keys=['delta','shifted','mu','gap','var','rem','h','alpha','pos_delta','neg_delta','pos_after','iso_m_max']
    df['abs_delta']=abs(df.delta);df['abs_new']=abs(df.shifted)
    keys+=['abs_delta','abs_new']
    for groups,name in [(['tag','bit'],'pooled'),(['tag','group','reader','source','head','sharp','bit'],'head'),(['tag','group','j','bit'],'page')]:
        x=df.groupby(groups)
        t=x[keys].mean();t['n']=x.size();t['max_m']=x.iso_m_max.max()
        t.to_csv(d/(name+'.csv'))
    records(d,'coefficients',coef);records(d,'source',source);records(d,'controls',controls)
    print('RTN',len(df),len(controls),df.iso_m_max.max())
if __name__=='__main__':finish(sys.argv[1])