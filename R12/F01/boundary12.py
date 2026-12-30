"""Descriptive, unplanned paired contrasts of existing rows only. No change to FA-FX or eligibility."""
from pathlib import Path
import os,csv,gzip,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from stats12_gate import describe
from stats12_extra import save_contrasts
D=Path(__file__).resolve().parent
def select():
 r={}
 with gzip.open(D/'results/p0/anonymous.csv.gz','rt',encoding='utf-8-sig',newline='')as f:
    for t in csv.DictReader(f):
        if t['cell']not in ['B_rtn','M_rtn','Q_rtn','B_rot','E_rot','N_rot','M_rot','Q_rot']:continue
        p=t['panel'];n=t['layout'];m=t['mask']
        if t['impl']=='raw' or t['decoder']not in ['FIT','soloK','FIX','CONST1','ORACLE']or p not in ('A','A22','C2'):continue
        if n not in ['12','21']:continue
        sig=(t['cell'],p,n,t['scope'],t['decoder'],m,t['group'],t['impl'],t['donor'])
        a=r.setdefault(sig,np.zeros((48,3))+np.nan)
        ix=int(t['j']);assert np.isnan(a[ix,0])
        a[ix]=[float(t['U']),-float(t['KL']),max(int(t['cut1']),int(t['cut2']))]
 return r
def probes():
 r=select();out={}
 def A(c,n,m,scope='GLOBAL',d='FIT'):
    x=r[c,'A',n,scope,d,m,'-','native','-']
    assert np.all(np.isfinite(x));return x
 for t in 'BM':
    c=t+'_rtn'
    for mask in ['10','11']:
        x=A(c,'12',mask);y=A(c,'12',mask,'ALL');u=y[:,0]-x[:,0]
        name=c+'.scope_all_minus_global.'+mask+'.'
        for i,k in enumerate(['U','negative_KL','cap']):out[name+k]=y[:,i]-x[:,i]
        for i,j,k in [(1,0,'lift'),(0,0,'no_cap'),(1,1,'both_cap'),(0,1,'new_cap')]:
            out[name+k]=u*((x[:,2]==i)&(y[:,2]==j))
 for t in ['G','Q']:
    def av(n,m,d='FIT'):
        return np.mean([A(k+'_rot',n,m,d=d)[:,0]for k in ('BENM'if t=='G'else 'Q')],0)
    for d in ['FIX','soloK']:
        a=av('12','11')-av('12','11'if d=='FIX'else'10',d)
        b=av('21','11')-av('21','11'if d=='FIX'else'10',d)
        for n,v in [('12',a),('21',b),('D',b-a)]:out[t+'.fit_minus_'+d+'.'+n]=v
    for impl in ['res','shift']:
        for phase in ['U','negative_KL']:
            differences=[];col=int(phase!='U')
            for k in ('BENM'if t=='G'else 'Q'):
                c=k+'_rot'
                pairs=[]
                for j in range(dict(B=3,E=4,N=4,M=4,Q=7)[k]):
                    x=r[c,'C2','12','GLOBAL','CONST1','-',str(j),impl,'BL']
                    y=r[c,'A22','12','GLOBAL','ORACLE','10',str(j),'native','-']
                    pairs.append(x[:,col]-y[:,col])
                differences.append(np.mean(pairs,0))
            out[t+'.'+impl+'.BL_minus_historical_rule.'+phase]=np.mean(differences,0)
 a=json.loads((D/'results/primary/primary.json').read_bytes())['families']['FX']['rows']
 out['FX.Q_rtn.retention_margin']=np.array(a['Q_rtn.G12']['value'])-.75*np.array(a['Q_rtn.I']['value'])
 return out
if __name__=='__main__':
 x=probes();r=describe(x);save_contrasts(D/'results/guide',r,'boundary')
 for k in x:
    if k.endswith(('.U','.D','margin','lift','.12','.21')):print(k,round(x[k].mean(),4),np.round(r[k]['ordinary'],3))
