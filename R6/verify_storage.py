"""Cross-check the server's fresh file reads, local raw records, archived inputs and the scoring dependencies."""
import json,hashlib,zipfile
from pathlib import Path
from prior import digest
P=Path(__file__).resolve().parent
R=P/'results'
def verify():
    receipt=json.loads((P/'storage_receipt.json').read_bytes())
    deps=['Doc_test/score_r6doc.py','Chart_test/score_r6chart.py','../R5/Doc_phase/score_phase.py','../第二任务/score_confirm96.py',
      '../第二任务/textvqa_confirm96.labels.json','../R5/Doc_phase/doc_phase96.labels.json','../read_trials.py']
    paths={k:digest(P/k)for k in deps}
    for key,d in receipt['data'].items():
        name={'../text96.json':'text_order.json','../textvqa_confirm96.zip':'../第二任务/textvqa_confirm96.zip'}.get(key,key.replace('../R5/','../R5/Doc_phase/'))
        assert digest(P/name)==d
        paths[name]=d
    with zipfile.ZipFile(P/'../第二任务/textvqa_confirm96.zip') as z:
        a=json.loads(z.read('index.json'));q=json.loads((P/'text_order.json').read_bytes())
        assert len(q)==len(a)==96 and len({u['index']for u in q})==96
        assert all(a[k['index']]=={n:t for n,t in k.items()if n!='index'}for k in q)
    total=0;count=0;result={}
    assert set(receipt['banks'])=={'IssueB','StoreK','StoreG','StoreN'}
    for name,contents in receipt['banks'].items():
        data=json.loads((R/(name+'.json')).read_bytes())
        observed={}
        for j,row in enumerate(data['items']):
            entries=row['storage'] if name=='IssueB'else {'image':row['file']}
            for key,v in entries.items():
                observed[f'{name}/p{j:04d}/{key}.bin']=[v['bytes'],v['sha']]
                total+=v['bytes'];count+=1
        assert observed==contents
        result[name]={'files':len(observed),'bytes':sum(p[0]for p in observed.values())}
    assert count==1152
    print('storage readback',count,total)
    return dict(confirmed=count,bytes=total,source=receipt['utc'],inputs=paths,receipt=digest(P/'storage_receipt.json'),banks=result)
if __name__=='__main__':verify()