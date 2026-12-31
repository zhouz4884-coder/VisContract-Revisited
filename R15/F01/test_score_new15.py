"""Self-test with invented data only. No file or label access."""
from copy import deepcopy
import json
import numpy as np
import score_new15 as s
import verify_new15 as v


def synthetic(seed):
    rng=np.random.default_rng(1337+seed)
    e=dict(choice=('GL' if seed%2 else 'GG'),choices={},summary={})
    q=dict(choice={},rows=[])
    for bg in ('actual','unit'):
        e['choices'][bg]={k:e['choice'] for k in ('joint','R','RV','postRV','post','KL1','median_KL1','position','sequence')}
        e['summary'][bg]={k:{a:float(a!=e['choice'])for a in ('GL','GG')}for k in e['choices'][bg]}
        pick='full' if bg=='actual' and seed>=2 else 'half'
        q['choice'][bg]={'R':'half','RV':pick,'RAV':'raw','KLpos':'full'}
    for j in range(12):
        q['rows'].append({bg:{a:{k:float(c!=a) for k,c in q['choice'][bg].items()}for a in ('raw','half','full')}
                            for bg in ('actual','unit')})
    def grade(j,a,b):
        x,y=float(a),float(b)
        X=x if x>50 else 0.
        Y=y if y>50 else 0.
        return dict(first=X,second=Y,U=min(X,Y),soft1=x,soft2=y,soft=min(x,y))
    data=[]
    for m,names in s.ARMS.items():
        for j in range(96):
            aux={}
            arms={}
            for arm in names:
                pair=rng.choice(np.array([0.,33.,50.,51.,73.2,90.,100.]),size=2)
                aux[arm]=dict(cut1=0,cut2=0,same1=int(arm=='BF'),KL1=float(rng.random()if arm!='BF'else 0.))
                arms[arm]=list(map(str,pair))
            data.append((m,j,aux,arms))
    rows=s.score(data,grade)
    expected=s.estimates(rows,s.choices(e,q),{})
    actual=v.verify(expected,rows,v.frozen_choices(e,q))
    assert actual['ok']
    expected['primary']['columns'][v.MAIN[0]]['mean']+=1.
    try:v.verify(expected,rows,v.frozen_choices(e,q))
    except ValueError:pass
    else:raise AssertionError('incorrect mean accepted')
    try:s.matrix(rows[:-1])
    except ValueError:pass
    else:raise AssertionError('coverage')
    actual.update(synthetic=True,case=seed,tamper_checks=2)
    return actual


if __name__=='__main__':
    print(json.dumps([synthetic(j)for j in [0,1,2,3]],allow_nan=False))
