"""Strictly answer-free monitor. Only emit control flags and tolerance readings."""
from inspect11 import *
import sys,os,time
def measure(job,j):
    data=read(Path(job)/('i%02d.json'%j));x=verify(row(data),read('../../R10/allow10.json'))
    mx=max(max(v['maxima']['ratio'],v['maxima']['identity_ratio']) for v in x['layouts'].values())
    native=all(a['sham']and a['nohook']and all(a['same'].values())for a in x['layouts'].values())
    plain=all(ctrl['native_match'] for a in data['entries'].values()for ctrl in a['uniform']['controls'].values())
    print(job,j,'max',round(mx,6),'native',native,'plain',plain,'peak',data['peak']>>20,flush=True)
    return mx,native,plain
if __name__=='__main__':
    for job in sys.argv[1:]:
        values=[measure(job,j)for j in range(48)if (Path(job)/('i%02d.json'%j)).is_file()]
        print('n max missed control',job,len(values),max([v[0]for v in values]or [0]),[sum(not v[i]for v in values)for i in (1,2)],flush=True)
