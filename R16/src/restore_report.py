"""Supplementary paired intervals and two distinct definitions of prediction accuracy."""
import numpy as np,json,sys
from pathlib import Path
from _stat_core import infer
def metrics(folder):
    target=folder/'dev_text/private_statistics'
    with np.load(target/'deep.npz')as p:
        strats=p['strata'].tolist()
        truth=p['truth'];i=p['focus_questions']
        conf=p['s']*p['t']<0
        y=np.take_along_axis(truth,i,axis=1)
        def pick(k):return np.take_along_axis(np.where(p[k+'_stop'],p[k+'_text'],-1),i,1)
        def avg(a,flag=None):
            if flag is not None:a=a[flag]
            return a.reshape(48,-1).mean(-1)
        c={};n={}
        for k,b in [('Restore','W0'),('Restore','N'),('Erase','N'),('Unrel','N'),('Erase','W0'),('N','W0'),
                  ('G','A'),('KswapG','KswapA'),('W0G','W0A')]:
            u,v=pick(k)==y,pick(b)==y
            for lbl,flag in [('conflict',conf),('aligned',~conf),('all',None)]:
                key=k+'-'+b+'_'+lbl
                c[key]=avg(u,flag)-avg(v,flag)
                f=flag if flag is not None else np.ones(len(y),bool)
                n[key]=dict(total=int(f.sum()*2),before=int(v[f].sum()),after=int(u[f].sum()),
                        fixed=int((u[f]&~v[f]).sum()),lost=int((~u[f]&v[f]).sum()))
        extra={}
        nd=p['N_d']*(p['s']*p['t'])
        kd=p['Kswap_d']*(p['s']*p['t'])
        for mask,lab in [((nd>0)&(kd<0),'flipped'),(np.ones(len(kd),bool),'all')]:
            d=y[:,::-1];a=pick('KswapA')[mask];g=pick('KswapG')[mask]
            extra[lab]=dict(n=int(a.size),donor_A=int((a==d[mask]).sum()),donor_G=int((g==d[mask]).sum()),
                       fixed=int(((a!=d[mask])&(g==d[mask])).sum()),lost=int(((g!=d[mask])&(a==d[mask])).sum()))
        return dict(n=48,counts=n,estimates=infer(c,strats,family=()),parents={k:v.tolist()for k,v in c.items()},strata=strats,conditional=extra)
for name in 'QEL':
    m=metrics(Path('out/formal_'+name+'/scores1'))
    with open('formal/recovery_'+name+'.json','x')as f:json.dump(m,f,allow_nan=False,indent=2)
    print(name,m['counts']['Restore-W0_conflict'],m['conditional'])
