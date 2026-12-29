"""Synthetic-only controls for geometry-independent grouping and fixed-width pricing."""
import json,sys,copy
from pathlib import Path
import numpy as np
import stat11 as core,stat11_test as helper,stat11_gap as gap


def unit(name,x):
    glob={'B':[4,9,14],'E':[5,11,17,23],'Q':list(range(28))}.get(name[0],[4,9,14,19])
    width=[1]*(max(glob)+1);groups=[[i]for i in glob]
    if name[0]in 'BE':
        for i in glob:width[i]=2
    if name[0]=='Q':groups=[glob[i:i+4]for i in range(0,28,4)]
    x['width']=width;x['groups']=groups;x['glob']=glob
    costs=np.random.default_rng(53).normal(size=(len(width),25))
    old=helper.mathref.make_panels(name[0],width,glob,costs)
    m={}
    for p,spec in old.items():
        m[p+'_H']=spec['high']
        for plan in spec['plans']:m[p+'_'+plan['side']+str(groups.index(plan['group']))]=plan['layout']
    x['U'].pop('Jrot1',None);x['U'].pop('Jrot2',None)
    if name in core.G:
        m['J']=[[2,1]for v in width];m['J'][glob[0]]=[1,2]
        for i in range(1,len(glob)):
            v=copy.deepcopy(m['J'])
            v[glob[i]],v[glob[0]]=v[glob[0]],v[glob[i]]
            k='Jrot'+str(i);m[k]=v
            x['U'][k]={'0':helper.spread(65+i),'IP':helper.spread(86+i)}
        m['12']=[[1,2]for v in width];m['21']=[[2,1]for v in width]
    x['layouts']=m
    x['bytes']={k:[1000+sum(w*sum(a)for w,a in zip(width,v))*(i+1)for i in range(48)]for k,v in m.items()}
    x['single']=copy.deepcopy(x['U'])
    x['metrics']={'first':copy.deepcopy(x['U']),'second':copy.deepcopy(x['U']),'kl':copy.deepcopy(x['U'])}
    x['single_metrics']=copy.deepcopy(x['metrics'])
    return x


def test(dest=None):
    u=helper.example();u['units']={k:unit(k,x)for k,x in u['units'].items()}
    ctr=gap.run(u,dest,legacy=False)
    assert len(ctr['new'])==24 and len(ctr['incomplete'])==0
    data=copy.deepcopy(u['units']['B_rot'])
    data['bytes']['J'][6]+=1
    helper.reject(gap._rotations,data,'B_rot')
    data=copy.deepcopy(u['units']['Q_rot'])
    data['layouts']['A150_K4'][4][1]+=1
    helper.reject(gap._certify_panels,'Q_rot',data)
    print('24 tables, wrong budget and wrong exposed groups rejected')


if __name__=='__main__':test(sys.argv[1]if len(sys.argv)>1 else None)