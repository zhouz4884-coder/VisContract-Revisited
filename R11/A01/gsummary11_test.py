"""No model interaction. Create and discard synthetic arrays in a fresh R11-only directory."""
import numpy as np
from pathlib import Path
import csv,gzip,contextlib,tempfile,io,math
import gsummary11 as g
def test():
    rng=np.random.default_rng(11)
    slots=[]
    for split,n,T in [('CAL12',12,4),('DEV2',24,2),('DEV1',24,2)]:
        for j in range(n):
            for pos in range((j%4+1)if split=='CAL12'else T):
                slots.append(dict(subset=split,j=j+(24 if split=='DEV1'else 0),pos=pos,turn=0 if split=='CAL12'else pos,N=80,s=1,rope_delta=0))
    for codec in ('rot','rtn'):
        src=[];L={};plans=dict(tag='Q',codec=codec,groups=[[0],[1]],cert={'12':dict(net=1.5,cap=84,sha='test')})
        for mode in (['0','C','ZERO','IP']if codec=='rot'else['0','C','ZERO']):
            if mode=='ZERO':L['12',mode]=L['12','0'];continue
            ids=[]
            for i in range(2):
                ids.append(len(src))
                src.append((i,i,1,2,'IP'if mode=='IP'else'LS','C'if mode=='C'else'0'))
            L['12',mode]=ids
        cols=list(g.METRICS)
        if codec=='rtn':
            for n in ('S','O','finite','stored_gamma'):cols.remove(n)
        x=rng.random((len(slots),len(src),4,len(cols)))
        x[...,cols.index('net_gain')]=0
        x[...,cols.index('delta_vis')]-=.55
        for i,slot in enumerate(slots):
            if slot['subset']=='CAL12':x[i,...,cols.index('E0')]=slot['j']
        with tempfile.TemporaryDirectory(dir=g.BASE)as d,contextlib.ExitStack()as log:
            pool=g.Pool(x,cols,slots,(.25,.75),'Q_'+codec)
            writer=g.Writer(Path(d),log)
            pool.aggregate(writer,src,L,plans,dict(heads=4,kv_heads=2))
            log.close()
            with open(Path(d)/'layout.csv',encoding='utf-8-sig')as h:summary=list(csv.DictReader(h))
            assert all(float(t['E0'])==5.5 for t in summary if t['subset']=='CAL12')
            assert all(abs(sum(float(t['delta_vis_'+n])for n in ('pos','neg','near'))-1)<1e-8 for t in summary)
            for label,t in writer.tot.items():
                if not label.endswith('.gz'):continue
                with gzip.open(Path(d)/label,mode='rt',encoding='utf-8-sig')as h:
                    rows=list(csv.DictReader(h))
                assert len(rows)==t and all(None not in item for item in rows)
            assert writer.tot['turns.csv.gz']==len(L)*96
            assert writer.tot['pages.csv.gz']==len(L)*60
            assert writer.tot['reader.csv.gz']==4*len(src)
            assert writer.tot['heads.csv.gz']==4*4*len(src)
            assert bool(writer.tot['gain_pairs.csv.gz'])==(codec=='rot')
            print('OK',codec,len(summary))
if __name__=='__main__':test()
