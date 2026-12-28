"""Delete each calibration page once. Only ask what changes in the discrete decision."""
import pandas as pd
from score import P,R,get,digest,canonical_name
from value_plan import select
def run():
    rec=[];choices=[]
    for tag in 'NMBE':
        env=get(canonical_name('Price',tag))['env']
        meta=env['prior'];cal=env['cal']
        assert len(cal)==12 and len({x['src'] for x in cal})==12
        all_rows=[select(meta,cal)]+[select(meta,cal[:i]+cal[i+1:])for i in range(12)]
        assert all_rows[0]['sets']==env['policy']['sets']
        key=meta['sources']['global'][-1]
        for name in ('mass','var','writer','read','joint'):
            sets=[d['sets'][name]for d in all_rows]
            rec.append(dict(tag=tag,method=name,last=key,selected=' '.join(map(str,sets[0])),retained=int(key in sets[0]),
              retained_loo=sum(key in z for z in sets[1:]),stable_loo=sum(sets[0]==z for z in sets[1:])))
            for j,s in enumerate(sets):choices.append(dict(tag=tag,method=name,dropped=j-1,selected=' '.join(map(str,s))))
    f=pd.DataFrame(rec);f.to_csv(R/'stability.csv',index=False);pd.DataFrame(choices).to_csv(R/'loo_actions.csv',index=False)
    print(f[f.method.isin(['writer','read','joint'])].to_string(index=False))
if __name__=='__main__':run()