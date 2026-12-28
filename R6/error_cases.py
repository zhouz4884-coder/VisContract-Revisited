"""Post-hoc error check. Treat any answer substring in a prediction as a match even if format is wrong."""
import re,unicodedata,json
from score import get,tab,R,P,put
import pandas as pd
def norm(x):return ''.join(w for w in unicodedata.normalize('NFKC',x).casefold() if w.isalnum())
def run():
    w=get('IssueB')['items'];r=get('ReadB')['items']
    labels={}
    for rel in ('R5/Doc_phase/doc_phase96.labels.json','第二任务/textvqa_confirm96.labels.json'):
        labels.update(json.loads((P.parent/rel).read_bytes()))
    grades=pd.read_csv(R/'source_answers.csv').set_index('qid')
    rows=[];passed=['bf','only_self','reader_19','reader_24','reader_29','reader_34'];failed=['only_readers','one_source']
    for i,(record,ans) in enumerate(zip(w,r)):
        for j,(q,z)in enumerate(zip(record['rows'],ans['rows'])):
            key=q['qid'];assert key==z['qid']
            a={**q['diag'],**z['answers']};l=grades.loc[key]
            strict=min(l[k]for k in passed)==100 and max(l[k]for k in failed)==0
            normrefs={norm(s)for s in labels[key]}-{''}
            assert normrefs
            hit=lambda name:int(any(v in norm(a[name]['text']) for v in normrefs))
            want=passed+['structural','joint'];reject=failed+['exchange','writer']
            literal=all(a[s]==a['bf']for s in passed) and norm(a['bf']['text'])in normrefs
            no_refs=all(not hit(s)for s in failed)
            core=strict and literal and no_refs
            strong=core and min(l[k]for k in want)==100 and max(l[k]for k in reject)==0 and all(not hit(s)for s in reject)
            rows.append(dict(task=record['set'],page=i,index=j,qid=key,strict=int(strict),literal_absent=int(core),plus_files=int(strong),
              anyref_struct=hit('structural'),anyref_exchange=hit('exchange'),anyref_joint=hit('joint'),anyref_writer=hit('writer')))
    t=pd.DataFrame(rows);assert len(t)==len(grades)==192 and t.qid.is_unique
    t.to_csv(R/'error_cases.csv',index=False)
    out={}
    for tag,g in t.groupby('task'):
        h={n:int(g[n].sum())for n in ('strict','literal_absent','plus_files')}
        for a,b in [('struct','exchange'),('joint','writer')]:
            tab(h,a+'-'+b,100*(g['anyref_'+a]-g['anyref_'+b]).groupby(g.page).mean().values,4)
        print(tag,h['strict'],h['literal_absent'],h['plus_files'],round(h['struct-exchange'],3),round(h['struct-exchange_family_lo'],3),round(h['struct-exchange_family_hi'],3))
        out[tag]=h
    assert t.set_index('qid').loc['docphase:54791','plus_files']==1
    put('relaxed_errors',out)
if __name__=='__main__':run()