"""Synthetic control and deterministic ranking checks, without any task score file."""
import numpy as np
from choice_check import supplement,EPS
from predv2_export import V,write,sha,get,utc
from predv2_mix import compute
from predv2_audit import flip,low,chosen,gap,bf16,run

def main():
    def check(ok):
        if not ok:raise AssertionError('test failed')
    def rejects(o):
        try: compute(o)
        except ValueError:return
        raise AssertionError('unapproved variable accepted')
    d={'ids':['a','b'],'available':True,'p0d':[1,-1],'e0':[10,2],'ec':[9,3],'energy':[20,5]}
    out=compute(d)
    check(out['pc']==[.9,-1.5] and out['rho']==[.9,1.5])
    check(out['above_one']==['b'] and out['nonpositive']==['b'])
    check(not compute(dict(d,e0=[1.e-12,2]))['available'])
    rejects(dict(d,extra_column=[1,2]));rejects(dict(d,ids=['a','a']))
    check(low([0,EPS,EPS*1.1])==[0,1])
    check(chosen([0,0,1])==[.5,.5,0.] and gap([0,0,1])==0.)
    check(flip([2,1],[1,2])==[[0,1]] and not flip([0,EPS],[2,1]))
    check(bf16(1+2**-8)==1. and bf16(-1.-3*2**-8)==-1.-2**-6)
    doc,rows,r=run()
    # Zero arrays are dummies only for verifying argument ordering of supplied CPU functions.
    # They are never passed into prediction and never saved as outcomes.
    n=0
    for cell in doc['cells'].values():
        ids=cell['ids'];dummy=np.zeros((len(ids),48))
        for panel in cell['panels'].values():
            for x in panel.values():
                if not x['available']:continue
                v=supplement(x['p0'],x['pc'],dummy,dummy,ids=ids,parent_ids=list(range(48)))
                check(v['w0'].tolist()==x['w0'] and v['wc'].tolist()==x['wc'])
                check(v['strict_pairs'].tolist()==x['strict_pairs'])
                n+=1
    result=dict(utc=utc(),script=sha(V/'predv2_test.py'),status='PASS',
                checks=['negative increment','rho>1','zero guard','field allowlist','unique ids','tie width','strict pairs','BF16 ties-to-even','supplied CPU functions on dummy zeros'],
                methods_crosschecked=n,rows=len(rows),max_identity_abs=r['max_identity_abs'])
    for p in ['predv2_audit.py','predv2_mix.py','predv2_export.py','choice_check.py']:
        result[p]=sha(V/p)
    write(V/'predv2_test.receipt.json',result)
    print(result['status'],n,len(rows))
if __name__=='__main__':main()
