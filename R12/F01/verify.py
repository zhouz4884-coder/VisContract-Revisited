"""Read-only reproduction from anonymous R12 tables. No data readers, prompts, model, GPU or network."""
import os,json,hashlib,csv,gzip,sys
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import numpy as np
import stats12,stats12_p1,second12
R=Path(__file__).resolve().parent
assert __debug__
def path(label):
 p=R/label
 if not p.is_relative_to(R)or p.resolve(strict=True)!=p:raise RuntimeError('unexpected path')
 return p
def read(label):return json.loads(path(label).read_bytes())
def h(label):
 v=hashlib.sha256()
 with path(label).open('rb')as f:
    while True:
        z=f.read(1048576)
        if not z:break
        v.update(z)
 return v.hexdigest()
def rows(stage):
 with gzip.open(path('results/'+stage+'/anonymous.csv.gz'),'rt',encoding='utf-8-sig',newline='')as f:
    for v in csv.DictReader(f):
        if v['impl']=='raw':continue
        if v['U']!='':
            assert abs(float(v['U'])-min(float(v['first']),float(v['second'])))<1.e-10
            assert abs(float(v['soft'])-min(float(v['soft1']),float(v['soft2'])))<1.e-10
        assert abs(float(v['KL'])-(float(v['KL_1'])+float(v['KL_2']))/2)<1.e-10
        yield v
def check(data,ref):
 for f in ('technical_valid','A','R','M','B','X_rtn','X_external','triggers','verdict','publication_potential'):
    assert data[f]==ref[f],f
def main():
 if (R/'SHA256.json').is_file():
    hdr=read('SHA256.json')
    for k,v in hdr.items():assert h(k)==v,k
    print('Checked files',len(hdr))
 v=read('verdict.json');stored=read('results/primary/primary.json')
 assert v['n_cal']==12 and v['n_dev']==48 and v['n_independent']==0 and not v['blind_accessed']
 flags=read('results/primary/verification.json')['flags']
 a=stats12.run(rows('p0'),flags)
 b=second12.run(rows('p0'),flags)
 verify=stats12.compare(a,b);ver2=stats12.compare(stored,b)
 assert verify['passed']and ver2['passed']
 check(a,v);check(stored,v)
 assert a['paired_indices_sha256']=='daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374'
 for family,n in [('FA',12),('FC1',16),('FB',24),('FC2',16),('FX',8)]:assert len(a['families'][family]['rows'])==n
 print('P0',v['verdict'],v['publication_potential'],a['triggers'],verify,ver2)
 records=[];add=[]
 if any(a['triggers'].values()):
    records=list(rows('p1'))
 if a['triggers']['S']:
    with path('results/p1/additive.csv').open(encoding='utf-8-sig')as f:
        for x in csv.DictReader(f):add.append({k:(w if k=='impl'else int(w)if k=='j'else float(w))for k,w in x.items()})
 c=stats12_p1.run(records,add,a,rows('p0'))
 assert c['scored_endpoints_ok']and c['scored_endpoints_complete']
 assert c['verdict']==a['verdict'] and not c['used_for_verdict']
 print('P1 verified',len(records),'additional records; decision unchanged.')
if __name__=='__main__':main()
