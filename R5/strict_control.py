"""Raw-logit ties are mandatory on the GPU. Require exact ranks/margins and cap downstream FP32 KL drift."""
from pathlib import Path
import json,numpy as np
from probe_summary import P,R,sha
def gate(m,a,b):
    assert set(m[a])==set(m[b])=={'kl','high','top','margin'}
    assert m[a]['top']==m[b]['top'] and m[a]['margin']==m[b]['margin']
    diff=max(float(np.max(np.abs(np.subtract(m[a][key],m[b][key])))) for key in ('kl','high'))
    assert diff<=1e-6,(a,b,diff)
    return diff
def check():
    report={}
    for directory in ('Patch','Cover'):
        for f in sorted(R.glob(directory+'?.json')):
            x=json.loads(f.read_bytes());ref='patch.py' if directory=='Patch' else 'cover.py'
            env=x['env'];assert env['script']==sha(P/ref)
            v=[]
            for t in x['items']:
                if directory=='Patch':
                    assert t['controls']
                    for i,h in (('10','self10'),('11','self11'),('00','full2')):v.append(gate(t['metrics'],i,h))
                else:
                    assert t['dup'] and t['output']['original']==t['output']['repeat']
                    v.append(gate(t['scores'],'original','repeat'))
            report[f.stem]=dict(pairs=len(v),diffs=sum(s>0 for s in v),largest=max(v),script=sha(P/ref))
    (R/'controls.json').write_text(json.dumps(report,indent=1)+'\n')
    print({k:v['largest']for k,v in report.items()})
if __name__=='__main__':check()