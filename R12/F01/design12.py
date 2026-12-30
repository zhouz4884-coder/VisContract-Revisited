import json,hashlib,sys,itertools,datetime
from pathlib import Path
from collections import Counter
from guard12 import *
GNUM=dict(B=3,E=4,N=4,M=4,Q=7)
REP=dict(B=[0,2],E=[2,3],Q=[4,6])
DEVICE=dict(B=0,E=0,N=0,M=1,Q=1)
ORDER=[0,24,1,25]+[k for k in range(48) if k not in [0,24,1,25]]
COLS='cell panel scope group background layout decoder mask donor impl'.split()
MASK=['00','10','01','11']
def taglist():
 for tag in 'BENMQ':
    for co in codeclist(tag):yield tag+'_'+co
def spec(cell,panel,layout,decoder='FIT',mask='-',group='-',background='-',donor='-',impl='native',scope='GLOBAL'):
 return dict(zip(COLS,[cell,panel,scope,str(group),background,layout,decoder,mask,donor,impl]))
def rows(cell,stage='P0'):
 tag,co=cell.split('_')
 bq=tag in 'BQ';rot=co=='rot'
 def a(*args,**kw):return spec(cell,*args,**kw)
 if stage!='P0':
    if not rot:return
    if stage=='S' and tag=='B':
        for bits in range(32):
            for i in ['switch','copy']:yield a('S','12','subset',f'{bits:05b}',2,'RAW',impl=i)
    if stage=='D':
        for g in REP.get(tag,[]):
            for donor in ('LL','GL','LG','GG','pL','pG','oL','oG','F'):yield a('D','12','direction','-',g,'ISO',donor,'project')
    return
 if co=='kivi':
    yield a('X','BF','BF','00',scope='ALL')
    yield a('X','22','FIT','00',scope='ALL')
    for n in ['24','42']:
        for r in MASK:yield a('X',n,'FIT',r,scope='ALL')
    return
 yield a('A','BF','BF','00')
 for n in ('11','12','21','22'):
    for r in MASK:yield a('A',n,'FIT',r)
 yield a('A','22','22self','11')
 for n in ['12','21']:
    for r in MASK:yield a('A',n,'FIT',r,scope='ALL')
    for name,r in [('soloK','10'),('soloV','01'),('stress','11')]:yield a('A',n,name,r)
    if rot:
        for r in MASK:yield a('A',n,'FIX',r)
        for name in ['IP','CONST12']:yield a('A',n,name,'10')
        if bq:
            for name in ['NORM','IPboth']:yield a('A',n,name,'11')
    else:
        for name,r in [('C','10'),('ZERO','00')]:yield a('A',n,name,r)
 for g in range(GNUM[tag]):
    for n in ['12','21']:
        for r in MASK:yield a('A22',n,'FIT',r,g)
        yield a('A22',n,'target','10'if n=='12'else'01',g)
        if not rot:
            for name,r in [('C','10'),('ZERO','00')]:yield a('A22',n,name,r,g)
    if rot:
        for name in ('CONST1','ORACLE'):yield a('A22','12',name,'10',g)
 if rot:
    for g in range(GNUM[tag]):
        for bg in ('ISO','CLEAN','RAW','CAL'):
            for name in ('L','G','P','T','H','Hc'):yield a('B','12',name,'-',g,bg)
        if g in REP.get(tag,[]):
            for bg,k,r in itertools.product(['RAW','CLEAN'],['T','H','Kfit'],['00','01']):yield a('V','21',k,r,g,bg)
    routes=['res','shift']+(['raw']if tag=='Q'else[])
    for n,i,u in itertools.product(('12','21'),routes,('LL','GL','LG','GG')):yield a('C1',n,donor=u,impl=i)
    for g,i,u in itertools.product(range(GNUM[tag]),routes,('LL','GL','LG','GG','BL','BG')):yield a('C2','12','CONST1',group=g,donor=u,impl=i)
def generate(r):
 return r['panel']!='B' or int(r['group'])in REP.get(r['cell'][0],[])
def name(r):return '.'.join(r[k]for k in COLS)
def grid(cell):
 t,c=cell.split('_')
 if c=='kivi':return [('ALL','24'),('ALL','42')]
 return [('GLOBAL','12'),('GLOBAL','21'),('GLOBAL','22'),('ALL','12'),('ALL','21')]
def build():
 import numpy as np,second12
 idx=np.random.default_rng(6123012).integers(0,24,(50000,48),dtype=np.int64);idx[:,24:]+=24
 raw=idx.astype('<i8').tobytes();assert H(raw)=='daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374'
 save(D/'tests/boot12.i64',raw)
 panels=Counter();keys=set()
 with (D/'jobs.expected.jsonl').open('x',encoding='utf8',newline='\n')as f:
    def emit(r):
        idx=key(r);assert idx not in keys
        keys.add(idx);panels[r['stage']+'_'+r['panel']]+=1
        f.write(json.dumps(dict(run='F01',execution_id=idx,**r),separators=(',',':'))+'\n')
    check=set()
    for cell in taglist():
        gpu=DEVICE[cell[0]]
        for scope,n in grid(cell):
            for j in range(12):
                for i in range(81):emit(dict(stage='CAL',gpu=gpu,j=j,panel='grid',cell=cell,scope=scope,layout=n,group='-',background='-',decoder='FIT',mask='11',donor='-',impl='single',candidate=i))
        for stage in ('P0','S','D'):
            for r in rows(cell,stage):
                if stage=='P0'and r['impl']!='raw':check.add(tuple(r[k]for k in COLS))
                for j in ORDER:
                    rec=dict(j=j,anonymous_parent=W['dev'][j]['parent'],split=W['dev'][j]['group'],generate=generate(r),**r)
                    emit(dict(stage=stage,gpu=gpu,**rec))
                    if stage=='P0'and j in [0,24]:emit(dict(stage='cross',gpu=1-gpu,**rec))
 assert check==set(second12.contract()),(len(check),len(set(second12.contract())),list(check-set(second12.contract()))[:2],list(set(second12.contract())-check)[:2])
 print(panels,len(keys))
 save(D/'jobs/expected.json',dict(n=len(keys),counts=panels,ordinary_arms=len(check),hash=hfile(D/'jobs.expected.jsonl'),stratified=H(raw)))
if __name__=='__main__':build()
