from pathlib import Path
import json,sys,math
from mech11_stats import verify
def read(x):return json.loads(Path(x).read_bytes())
def row(r):
    return dict(**{k:r[k]for k in ['j','src','qids','N','s','tag']},**r['entries'][r['tag']+'_rot']['intervention'])
def audit(job,j):
    a=read(Path(job)/('i%02d.json'%j));b=verify(row(a),read('../../R10/allow10.json'))
    assert all(a['entries'][a['tag']+'_rot']['match'].values())
    print(job,j,a['peak']>>20,round(a['sec'],2),{k:[t['local'],t['sham'],t['nohook'],t['same'],t['maxima']['ratio']]for k,t in b['layouts'].items()})
    for cell,u in a['entries'].items():
        ctrl=u['uniform']['controls']
        answers=u['uniform']['answers']
        print(cell, 'zero path mismatch ids/logits', sum(not v['native_match']for v in ctrl.values()),sum(not v['native_logit']for v in ctrl.values()),'zero BF',answers['BF']['0']['sha']==answers['BF']['ZERO']['sha'])
        for lay,rules in answers.items():
            for g,rec in rules.items():
                for key,seq in zip(('first','own'),rec['sequence']):
                    y=rec[key]
                    assert seq['length']==len(seq['top'])==len(seq['ids'])==len(y['ids'])+int(y['eos'])<=24
                    assert seq['ids'][:len(y['ids'])]==y['ids']
                    mm=[i for i,(t,(k,o,d))in enumerate(zip(seq['ids'],seq['top']))if t!=k and d>0]
                    if mm:print('nonmatching token, inspect stop identity',lay,g,key,mm)
        print('batch',[(p,u[p+'_batch']['n'],round(u[p+'_batch']['first_s']+u[p+'_batch']['own_s'],1))for p in ('A150','A22')])
if __name__=='__main__':
    for j in sys.argv[2:]:audit(sys.argv[1],int(j))
