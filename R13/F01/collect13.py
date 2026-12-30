"""Collect only numeric diagnostics, never prompts, answers, feature vectors or weights."""
from protocol13 import *
import pandas as pd
def do():
    root=read(Z/'source-map.json')
    folder=Z/'checks';folder.mkdir()
    rows=[];rays=[];slope=[];slides=[];brief={};meta={};ledger=[]
    for m in 'BENMQ':
        f=Z/root[m]/m
        cal=read(f/'cal/summary.json')
        dev=read(f/'features/summary.json')
        stored=read(f/'env.json')
        meta[m]={k:stored[k]for k in ('device','prior_env','torch','cuda','seed','transformers','tf32','det','bench','version','native_hash')}
        brief[m]={}
        for n,x in [('cal',cal),('dev',dev)]:
            brief[m][n]={k:x.get(k)for k in ('eta','visible_heads','Q','empty_visual_sites','ties','no_text_sites','denom','cpu_check','joint','skipped','sums')}
        for name,pop in [('cal',12),('features',48)]:
            for j in range(pop):
                row=read(f/name/f'p{j:02d}.json')
                ledger.append(dict(model=m,phase=name,j=j,sec=row['time'],peak=row['peak']))
                for a,h in (row.get('endpoint') or {}).items():
                    c=h.get('check',h.get('counts',h))
                    slides.append(dict(model=m,phase=name,j=j,arm=a,**{k:c.get(k)for k in ('calls','layers','positions','vision_bias','fp64','scope_error','fp32norm','fp32free','fp32_reduce','rank32moves','native_gap','changed','identity','sec')}))
                if name=='cal':
                    for i,t,b,global0,n,gain,A,B,C in row['moments']:
                        slope.append(dict(model=m,source=int(i),side='KV'[int(t)],bit=int(b),part='GLOBAL'if global0 else 'LOCAL',n=n,fit=gain,A=A,B=B,C=C))
                for a in row['detail']['sites']:
                    out={k:a[k]for k in ('turn','layer','heads','N','bf_update2','top1','B_F','d2','KL_in','comp_joint','comp_head','mass_identity') if k in a}
                    for k in ('head_HHH','joint_HHH','joint_BF','joint','Q'):
                        for key,v in (a.get(k)or{}).items():
                            if isinstance(v,(int,float)):out[k+'_'+str(key)]=v
                    for side,flags in a.get('eta',{}).items():
                        for which,v in flags.items():
                            for k,val in v.items():out[side+which+k]=val
                    rows.append(dict(model=m,phase=name,j=j,**out))
                    for key,val in (a.get('rays')or{}).items():
                        rays.append(dict(model=m,j=j,phase=name,layer=a['layer'],turn=a['turn'],arm=key,**{k:v for k,v in val.items() if isinstance(v,(int,float))}))
    frame=pd.DataFrame(slope)
    def reduce(df):
        v=df.groupby(['model','side','bit','part']).agg(n=('n','sum'),A=('A','sum'),B=('B','sum'),C=('C','sum'),fit=('fit','first')).reset_index()
        v['rho']=v.B/v.A;v['nu']=v.C/v.A
        v['slope_gain']=v.A/v.B;v['mse_gain']=v.B/v.C
        return v
    for name,df in [('slope',pd.concat([reduce(frame),reduce(frame.assign(part='ALL'))])),('sites',pd.DataFrame(rows)),('rays',pd.DataFrame(rays)),('probes',pd.DataFrame(slides)),('timing',pd.DataFrame(ledger))]:
        df.to_csv(folder/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    seal(folder/'summary.json',brief);seal(folder/'environment.json',meta)
    print(len(rows),len(ledger),len(slides))
if __name__=='__main__':do()
