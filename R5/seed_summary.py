"""Average over seeds within a parent, then bootstrap over parents."""
from probe_summary import R,P,j,ci,sha
from board import cij
import json,sys,pandas as pd,numpy as np
sys.path.insert(0,str(P/'Doc_ring'))
import score_ring
def run():
    v=j('SeedG');base=j('ConfirmG');names=v['env']['acts']
    assert v['env']['archive']==base['env']['inputs'] and len(base['items'])==len(v['items'])==96
    rows=[];hits=0
    for rec,confirm in zip(v['items'],base['items']):
        assert rec['src']==confirm['src'] and rec['qid']==confirm['rows'][0]['qid']
        answers=rec['output'];assert answers['global5_ring0']['ids']==answers['duplicate']['ids']
        for h in range(4):
            item=dict(seed=h,qid=rec['qid'],image=rec['src'])
            for arm in names:
                y=answers[arm+str(h)]
                if h==0 and arm!='global5_tied':
                    old=confirm['rows'][0]['output'][arm]
                    hits+=int(y['ids']==old['ids'])
                item[arm]=100*score_ring.score_id(item['qid'],y['text'])
            rows.append(item)
    f=pd.DataFrame(rows);assert len(f)==384 and f.image.nunique()==96
    f.to_csv(R/'seed_scores.csv',index=False)
    tab=f.groupby('image')[names].mean()
    out=dict(cross_batch_same=hits,compared=96*4)
    draws=np.random.default_rng(713).integers(96,size=(50000,96))
    for name in names:
        cij(out,name,ci(tab[name].values))
        if name!=names[0]:
            diff=(tab[names[0]]-tab[name]).values
            cij(out,'vs_'+name,ci(diff))
            out[name+'_simlo'],out[name+'_simhi']=np.quantile(diff[draws].mean(1),[.025/4,1-.025/4])
    (R/'seed_summary.json').write_text(json.dumps(out,indent=1)+'\n')
    print(f.groupby('seed')[names].mean().round(2).to_string())
    for name in names[1:]:print(name,round(out['vs_'+name],3),round(out[name+'_simlo'],3),round(out[name+'_simhi'],3))
if __name__=='__main__':run()