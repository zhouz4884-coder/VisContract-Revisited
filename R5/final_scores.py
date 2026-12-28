"""All 96 unseen parent IDs, locked choices, 6 standalone byte streams per image, every generated answer scored."""
from probe_summary import j,P,R,sha
from ring_summary import summary
import pandas as pd,json,sys,math
sys.path.insert(0,str(P/'Doc_ring'))
from score_ring import score_id
from file_summary import expected
def main():
    f=j('FilesFinal');v=j('ConfirmG');b=f['writer'];c=b['layout']
    assert f['env']['vision_removed'] and b['script']==sha(P/'final_file.py') and c['layout_code']==sha(P/'final_layout.py')
    assert c['prior']==j('FilesMini')['env']['source']
    assert c['images']==v['env']['inputs']==sha(P/'Doc_ring/doc_ring96.zip') and c['questions']==v['env']['questions']
    assert len(f['items'])==len(v['items'])==96
    modes=b['argv'][6].split(',');records=[];pages=[]
    for p,q in zip(f['items'],v['items']):
        assert p['src']==q['src'] and p['index']==q['index']and p['tag']=='ring'
        assert len(p['rows'])==len(q['rows'])==1
        u=p['rows'][0];z=q['rows'][0];key=u['qid'];assert key==z['qid']and u['native']is not None
        assert p['s']==6 and p['N']==256 and p['pos']==262
        rec=dict(task='ring',qid=key,image=p['src'],native=100*score_id(key,u['native']['text']),bf=100*score_id(key,u['replay']['text']),
             native_same=int(u['native']['ids']==u['replay']['ids']and u['native']['end']==u['replay']['eos']))
        pg=dict(qid=key,image=p['src'])
        for label in modes:
            w=p['cost'][label];out=u['output'][label];ref=z['output'][label]
            assert w['counts']==v['env']['settings'][label]
            bound=52+4*34+6*4*34*4*256+sum(expected(n,4,256)for n in w['counts'])
            assert w['bytes']==bound<=1944252 and w['raw']==36487168
            pg[label]=w['bytes']
            rec[label]=100*score_id(key,out['text'])
            rec['same_'+label]=int(out['ids']==ref['ids'] and out['eos']==ref['eos'])
            rec['trunc_'+label]=int(not out['eos'])
        records.append(rec);pages.append(pg)
    a=pd.DataFrame(records);assert a.image.is_unique and a.qid.is_unique
    pd.DataFrame(pages).to_csv(R/'final_bytes.csv',index=False)
    primary=['global5','global5_uniform','calibrated_ring','sqrt_ring']
    pairs=[('global5_ring',k)for k in primary+['last_ring','bf','native']]
    summary(a,'final_file',pairs,modes+['bf','native','native_same'],4)
    print('cross-run equal sequences',a[['same_'+k for k in modes]].sum().to_dict())
if __name__=='__main__':main()