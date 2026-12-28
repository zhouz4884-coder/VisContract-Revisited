"""Compare paired four-layer counterfactuals with attention-only and readout measures."""
from pathlib import Path
import sys,pandas as pd,numpy as np
from read_trials import grade,paired
import json
def analyze(raw):
    data=json.loads(raw.read_text('utf8'));block=[];layers=[]
    for page in data['items']:
        for row in page['rows']:
            ans=row['output'];qq=row['key'];obs=pd.DataFrame(row['telemetry'])
            assert len(obs)==28
            ref=grade(qq,ans['ref']['text'])[0]
            for j in range(28): layers.append(dict(q=qq,layer=j,**row['telemetry'][j]))
            for b in range(7):
                start=b*4;sl=obs.iloc[start:start+4];v={}
                for a in ('skip','mass','mean'):
                    k=a+str(b)
                    v['only' if a=='mass' else a]=grade(qq,ans[k]['text'])[0]
                    v[a+'_kl']=row['first_kl'][k]
                    v[a+'_change']=int(ans['ref']['ids']!=ans[k]['ids'])
                block.append(dict(q=qq,id=page['id'],start=start,ref=ref,**v,**sl.mean().to_dict()))
    z=pd.DataFrame(block)
    tab=z.groupby('start').mean(numeric_only=True)
    # The visual mass telemetry is named mass: avoid collision with mass-only answer.
    diag=['mass','mass_last','mass_max','maxprob','relative_d','relative_d_last','content','detail','normalization','ratio','relative_raw','concentration']
    stats=tab[['ref','skip','only','mean','skip_change','skip_kl','mass','relative_d','detail','normalization']].round(5)
    print(raw.stem);print(stats.to_string())
    z['gap']=z.ref-z['skip']
    z['changed']=(z.ref-z['skip']).abs()
    s=z[diag+['skip_kl','gap','changed']].corr(method='spearman')[['skip_kl','gap','changed']].iloc[:-3]
    print(s.round(3).to_string())
    # Question-conditional Spearman: compare 7 block ranks for each example. Ties averaged.
    rr=z.groupby('q')[diag+['skip_kl','changed']].rank()
    cc=pd.DataFrame([{k:g[k].corr(g['skip_kl']) for k in diag} for _,g in rr.groupby(z.q)])
    out=Path(__file__).parent/'结果';name=raw.name.split('_')[0]
    z.to_csv(out/(name+'_blocks.csv'),index=False);pd.DataFrame(layers).to_csv(out/(name+'_layers.csv'),index=False)
    rep=dict(internal_check=dict(max_identity_error=float(max(o['identity_max'] for o in layers)),max_rel=float(max(o['sdpa_rel'] for o in layers))),
             block=stats.to_dict(orient='index'),pooled=s.to_dict(),mean_within_spearman=cc.mean().to_dict())
    print('within',cc.mean().round(3).to_dict());(out/(name+'_mech.json')).write_text(json.dumps(rep,indent=2)+'\n')
if __name__=='__main__':
    for f in sys.argv[1:]:analyze(Path(f))
