"""Offline GQA short-answer exact match. Read labels only in this local module."""
from pathlib import Path
import json
_REFS=json.loads(Path(__file__).with_name('gqa_refs.local.json').read_bytes())

def normalize(text):
    # Format only: no extracts, aliases, substitutions or article removal.
    return ' '.join(str(text).casefold().split()).rstrip('.,!?').rstrip()

def score_id(key,text):
    return float(normalize(text)==_REFS[key]['answer'])

def literal_id(key,text):
    return float(text==_REFS[key]['answer'])

if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        for k,x in _REFS.items():
            a=x['answer']
            assert score_id(k,a)==literal_id(k,a)==score_id(k,' '+a.upper()+'.')==1
            assert score_id(k,'')==score_id(k,'not '+a)==score_id(k,a+' or other')==0
        print('passed',len(_REFS))
    else:
        from statistics import mean
        d=json.loads(Path(sys.argv[1]).read_bytes())
        if set(d)!=set(_REFS):raise ValueError('Require one string per question ID')
        for g in ('all','same','apart'):
            refs={k:x for k,x in _REFS.items() if g=='all' or x['group']==g}
            for f in (score_id,literal_id):
                acc={k:f(k,d[k]) for k in refs}
                both=[min(v for k,v in acc.items() if refs[k]['index']==i) for i in {x['index'] for x in refs.values()}]
                bytype={cat:mean(v for k,v in acc.items() if refs[k]['task']==cat) for cat in ('color','hposition')}
                print(g,f.__name__,dict(n=len(acc),overall=mean(acc.values()),both=mean(both),**bytype))
