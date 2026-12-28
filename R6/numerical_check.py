"""Compare original and repaired trials with sample identities held fixed, recording failures not just pass rates."""
from score import get,R,put,digest
import json,numpy as np,pandas as pd
def main():
    a=get('MainB')['items'];b=get('MainFixB')['items']
    assert len(a)==len(b)==192
    rows=[]
    for x,y in zip(a,b):
        assert all(x[k]==y[k] for k in ('qid','src','input','index','set'))
        L=x['input']['length']-x['input']['end']
        c,d=x['control'],y['control']
        assert c['native']==d['native']
        rows.append(dict(qid=x['qid'],length=L,task=x['set'],old=c['kl_to_native'],new=d['kl_to_native'],
               old_same=int(c['top_same']),new_same=int(d['top_same']),changed=int(x['answers']['full']!=y['answers']['full']),
               any_changed=int(x['answers']!=y['answers'])))
    tab=pd.DataFrame(rows);bad=tab[tab.length==33];other=tab[tab.length!=33]
    assert len(bad)==18 and bad.old_same.sum()==0 and bad.new_same.sum()==18 and bad.new.max()<.01
    assert other.any_changed.sum()==0
    tab.to_csv(R/'replay_check.csv',index=False)
    diag=get('NumericB')['items'];trace=get('TraceB')['items']
    ans=dict(original=digest(R/'MainB.json'),fixed=digest(R/'MainFixB.json'),target=len(bad),
      before=float(bad.old.max()),after=float(bad.new.max()),full_after=float(tab.new.max()),other_unchanged=int(len(other)),
      reference_changes=int(tab.changed.sum()),controls=len(diag),locations=[])
    for item in diag:
        for kind in ['bf','float']:
            z=item[kind]
            vals={w:float(z[w]['kl'])for w in ['native_cut','native_explicit','explicit_cut']}
            ans['locations'].append(dict(qid=item['qid'],condition=kind,flagged=item['flagged'],embedding=z['embedding_gap'],
                first_layer=float(np.max(z['max_per_layer'][1])),**vals))
    for item in trace:
        if item['n']==33:
            assert item['drift']['sdpa']['at']==32 and item['sdpa']['split']['explicit_error'][-1]>10
            assert item['chunk']['kl']<.01 and item['future']['kl']<.01
    put('numerical_check',ans)
    print({k:v for k,v in ans.items()if k!='locations'})
    print(pd.DataFrame(ans['locations']).groupby(['condition','flagged']).native_cut.max())
if __name__=='__main__':main()