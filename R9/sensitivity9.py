"""Additional within-page metric checks, separate from the primary interaction."""
from recheck import *
import pandas as pd
def run(d):
    p=Path(d)
    q=pd.read_csv(p/'scores.csv');q=q[q.model.isin(list('BENM'))].copy()
    q['average']=(q['first']+q['second'])/2
    q['two_correct']=(q.U>=100.-1.e-6)*100
    out=[]
    for k in ['U','first','second','average','two_correct','KL']:
        v=q.pivot_table(index='idx',columns='k',values=k)*(-1 if k=='KL'else 1.)
        assert len(v)==24
        gaps={n:v['2_'+n]-v['1_'+n]for n in ['ls','only','other','all','norm']}
        terms={'gain1':v['1_only']-v['1_ls'],'gain2':v['2_only']-v['2_ls'],'interaction':gaps['ls']-gaps['only'],
               'on_adjusted':gaps['other']-gaps['all'],'against_other':gaps['other']-gaps['only'],
               'against_norm':gaps['norm']-gaps['only'],'against_K2':v['1_only']-v['2_ls']}
        for test,x in terms.items():out.append(dict(metric=k,key=test,**paired(x.values,'value',4)))
    write(p,'metric_checks',out)
if __name__=='__main__':run(sys.argv[1])