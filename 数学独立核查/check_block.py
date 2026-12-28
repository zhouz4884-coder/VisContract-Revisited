"""Descriptive cross-check: local diagnostic vs the recorded four-layer intervention."""
import numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
def load(name):
    p=D.parent/'结果'
    a=pd.read_csv(p/(name+'_layers.csv'))
    z=pd.read_csv(p/(name+'_blocks.csv'))
    assert len(a)==4*len(z)
    a['start']=4*(a['layer']//4)
    a['cross']=a.relative_d_last**2-a.content_last**2-a.normalization_last**2
    a['inner_cos']=a['cross']/(2*a.content_last*a.normalization_last+1e-30)
    assert a.inner_cos.abs().max()<1.01
    a['skip_proxy']=a.relative_d_last**2
    a['mass_proxy']=a.content_last**2
    a['mean_proxy']=a.detail_last**2
    u=a.groupby(['q','start'])[['skip_proxy','mass_proxy','mean_proxy']].sum().reset_index()
    assert not u.duplicated(['q','start']).any()
    z=z.merge(u,on=['q','start'],validate='1:1')
    print(name,len(a),len(z),z['q'].nunique(),z['id'].nunique(),'negative_fraction',round((a.cross<0).mean(),4),'cos_med',round(a.inner_cos.median(),4))
    return z
def col(z,method='proxy'):
    return z[[m+'_'+method for m in ('skip','mass','mean')]].to_numpy()
def run():
    data={k:load(k) for k in ('Md','Me','Mt')}
    train=data['Md']
    fixed=train.groupby('start')[['skip_kl','mass_kl','mean_kl']].mean().to_numpy().argmin(1)
    print('dev choice',fixed)
    for name,z in data.items():
        p=col(z)
        kl=col(z,'kl')
        grade=z[['skip','only','mean']].to_numpy()
        r=np.arange(len(z))
        for method,idx in {
            'skip':r*0,'mass':r*0+1,'mean':r*0+2,'dev_per_layer':fixed[(z.start//4).to_numpy()],
            'local':p.argmin(1),'oracle_kl':kl.argmin(1),'oracle_score':grade.argmax(1)}.items():
            print(name,method,round(kl[r,idx].mean(),5), round(grade[r,idx].mean(),5),
                  round((kl[r,idx]==kl.min(1)).mean(),4),np.bincount(idx,minlength=3).tolist())
        print('ref',round(z.ref.mean(),5),'same_layer_overlap',len(set(train['id']) &set(z['id'])))
if __name__=='__main__':run()

