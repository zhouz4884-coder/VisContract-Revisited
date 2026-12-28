"""Analysis for the separately forecast interleaved convolution and attention model."""
import sys,json,numpy as np,pandas as pd
from score import get,put,tab,digest,R,grade
def run(name='LiquidV'):
    v=get(name);meta=v['env'];layers=sorted(meta['full']+meta['local'])
    assert layers==list(range(2,24,2)) and len(v['items'])==192
    rows=[];singles=[]
    for q in v['items']:
        k=q['qid'];assert q['dup']and q['answers']['full']==q['answers']['duplicate']and q['length']+24<256
        r=dict(task=q['set'],image=q['src'],qid=k,n=q['n'],length=q['length'],native=q['native'],drift=q['kl'],seq=q['seq'],teacher=int(q['teacher']))
        for arm,a in q['answers'].items():
            r[arm]=grade(k,a['text']);r['trunc_'+arm]=int(not a['eos'])
        for lab,h in [('drop',-1),('keep',1)]:
            r[lab+'_gap']=h*(r[lab+'_global']-.5*(r[lab+'_left']+r[lab+'_right']))
            r[lab+'_tail']=h*(r[lab+'_global']-r[lab+'_last'])
        vals={i:np.mean(q['cost'][str(i)])for i in layers}
        effects=[]
        for i in layers:
            s=dict(task=q['set'],image=q['src'],qid=k,layer=i,kind=meta['types'][i],kl=vals[i])
            if i-2 in vals and i+2 in vals:s['diff']=vals[i]-.5*(vals[i-2]+vals[i+2])
            if i in meta['groups']['global']:effects.append(s['diff'])
            singles.append(s)
        r['B']=np.mean(effects);rows.append(r)
    a=pd.DataFrame(rows);b=pd.DataFrame(singles)
    assert a.qid.is_unique and a.image.is_unique
    a.to_csv(R/(name+'_scores.csv'),index=False)
    b.groupby(['task','layer','kind']).mean(numeric_only=True).reset_index().to_csv(R/(name+'_layers.csv'),index=False)
    result=[]
    for key,g in a.groupby('task'):
        s=dict(tag='V',task=key,n=len(g),native_n=int(g.seq.count()),native_equal=int(g.seq.sum()),native_first=int(g.native.sum()),
               min_input=int(g.n.min()),max_input=int(g.n.max()),last=int(g.length.max()),max_drift=float(g.drift.max()))
        for col in ('full','thin','keep_global','drop_global','no_global','no_local','B','drop_gap','keep_gap','drop_tail','keep_tail'):tab(s,col,g[col],6)
        result.append(s)
        print(name,key,{h:round(s[h],4) for h in ['native_equal','native_first','max_drift','full','thin','drop_global','keep_global','B','B_lo','B_hi','drop_gap','keep_gap']})
    put(name+'_summary',dict(sha=digest(R/(name+'.json')),rows=result))
    pd.DataFrame(result).to_csv(R/'liquid.csv',index=False)
if __name__=='__main__':run(*sys.argv[1:])
