"""CPU-only B2 fixture. No real task results or filesystem writes."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import io
from unittest.mock import patch
import numpy as np
import dp10 as d
import dp10_score as b
import dp10_transfer as z


def build(tag,codec,rate,delta=4.,same=False):
    a=[[1,2],[2,1]];p=[[2,1],[1,2]]
    lo,hi=('LS','IP') if codec=='rot' else ('RTN','SHIFT')
    def arm(n):return p if n.endswith('_'+hi) and not same else a
    layouts={'J':a,'F':p}
    if tag=='Q':layouts={'Q_swap':p}
    bases=['CF','POOL']
    if rate==1.25 and tag!='Q':bases.append('CC')
    for f in bases:
        for g in (lo,hi):layouts[f+'_'+g]=arm(f+'_'+g)
    if codec=='rot' and tag!='Q':
        layouts['CF_CONST12']=a
        if rate==1.25:
            for j in range(12):
                layouts[f'CF_LS_loo{j:02d}']=a
                layouts[f'CF_IP_loo{j:02d}']=p if j<10 and not same else a
    rules=[lo,hi]+(['CONST12'] if codec=='rot' else [])
    rows=[dict(name=k,rule=g,sha=d.h(u)) for k,u in layouts.items() for g in rules]
    lock=dict(meta=dict(tag=tag,codec=codec,rate=rate,rules=[lo,hi],cap=4),
              deploy_all=rows,layouts=layouts,cal_ids=list(range(12)),local_sha='x',protocol='x')
    def raw(v,n=100):return [dict(U=v,first=v,second=100,both=int(v==100),kl=[.2,.1],bytes=n) for _ in range(48)]
    X={('BF16','BF16'):raw(100,200)}
    for g in rules:
        X[d.h(a),g]=raw(90 if g==hi else 80)
        X[d.h(p),g]=raw(90+delta if g==hi else 77)
    with patch.object(d,'load',lambda f:lock),patch.object(d,'_read',lambda p:b'none'):
        picked=z.collect(d.ROOT,X)
        X[d.h(a),lo][0]['bytes']=99
        try:z.collect(d.ROOT,X)
        except ValueError:pass
        else:raise AssertionError('unequal cost not rejected')
    return picked


def main():
    rows=[dict(parent=i)for i in range(48)]
    class FakePath:
        def __truediv__(self,k):return self
        def open(self,*a,**kw):return io.StringIO()
    with patch.object(b,'_allow',lambda:rows),patch.object(d,'_safe_dir',lambda *x:FakePath()),\
         patch.object(d,'_read',lambda p:b'none'),patch.object(d,'_write',lambda p,x:None):
        raw=[build(tag,'rot',1.25,same=(tag=='M')) for tag in b.CHECKPOINTS]
        raw.extend([build('Q','rot',1.25),build('B','rtn',1.5),build('M','rtn',1.5)])
        stats=z.aggregate(raw,'fake')
        test=stats['gate']
        assert test['controls_pass'] and test['outer_coverage_complete']
        assert test['primary']['same_layout']==1
        assert np.isclose(test['primary']['U'],3.) and np.isclose(test['primary']['lo_adj'],3.)
        assert np.isclose(test['G']['U'],10.) and np.isclose(test['total']['U'],13.)
        assert test['common_CAL_positive']==10
        assert np.isclose(test['leave_model']['M'],4.)
        assert z._gate({'summary':[],'drop_model':[]})['controls_pass'] is None
        print('synthetic B2 paired losses, same-layout zeros, exact billing, omitted CAL, decisions passed')

if __name__=='__main__':main()
