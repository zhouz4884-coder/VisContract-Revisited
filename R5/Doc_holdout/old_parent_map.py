"""Build the old page -> anonymized parent crosswalk without scoring fields or answer text."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,re
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'VisContract_P14_2/results/p166_docvqa_hash_grouped_inputs/validation/docvqa_samples.jsonl'
VA=ROOT/'baseline_matrix_v3/configs/datasets/v3/docvqa_full_inputs.jsonl'
def H(x):return hashlib.sha256(x.encode() if isinstance(x,str)else x).hexdigest()
def enc(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def save(name,b):
    p=HERE/name
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('refuse changing '+name)
    else:
        with p.open('xb')as f:f.write(b)
def val(s,key):
    r=re.search(r'"'+key+r'"\s*:\s*("(?:[^"\\]|\\.)*"|\d+)',s)
    if not r:raise ValueError(key)
    return json.loads(r.group(1))
def page_ids(n):
    f=ROOT/'VisContract_再研究/结果'/('Base'+str(n)+'.csv')
    ids={line.partition(',')[0].rsplit('_q',1)[0] for line in f.open(encoding='utf8') if line.startswith('docvqa_')}
    assert len(ids)==n
    return ids
def read_r5(study):
    out=[]
    for tag in ['Q','3','G','L','I','H']:
        f=HERE.parent/'results'/(study+tag+'.json')
        raw=f.read_text(encoding='utf8')
        # Only qid and image hashes, do not parse model scores.
        keys=re.findall(r'"qid"\s*:\s*"([^"]+)"',raw)
        imgs=re.findall(r'"image"\s*:\s*"([a-f0-9]{64})"',raw)
        assert len(keys)==len(imgs) and len(keys)==len(set(keys))
        d={k:h for k,h in zip(keys,imgs) if k.startswith('docvqa_')}
        assert len(d)==(12 if study=='Cal' else 27)
        out.append(d)
    assert all(z==out[0] for z in out)
    return out[0]
def crosswalk():
    if not __debug__:raise ValueError('run without -O')
    a,b=page_ids(32),page_ids(27)
    assert not a&b
    data=defaultdict(set);ordinal={}
    for l in VA.open(encoding='utf8'):
        d=val(l,'source_cluster_id')
        assert d.startswith('docvqa:ucsf:')
        page=(d.removeprefix('docvqa:ucsf:'),val(l,'original_image_sha256'))
        data[val(l,'question_sha256')].add(page)
        ordinal[val(l,'original_split_row')]=page
    assert len(ordinal)==5349
    by=defaultdict(list)
    for l in OLD.open(encoding='utf8'):
        pg=val(l,'image_id')
        if pg not in a|b:continue
        i=int(re.search(r'docvqa_(\d+)\.jpg$',val(l,'image_path')).group(1))
        x=H(val(l,'question'))
        by[pg].append((x,i,val(l,'sample_id'),val(l,'image_sha256')))
    assert len(by)==59
    saved={}
    for pg,rows in by.items():
        assert len(rows)==3
        choices=set.intersection(*(data[x] for x,_,_,_ in rows))
        assert len(choices)==1
        src,h=next(iter(choices))
        assert all(ordinal[i]==(src,h) and pg=='docvqa_'+sha[:16] for _,i,_,sha in rows)
        saved[pg]=(H(src),h,rows)
    ca,va=read_r5('Cal'),read_r5('Val')
    assert {k.rsplit('_q',1)[0] for k in ca}<=a and {k.rsplit('_q',1)[0] for k in va}==b
    mapping={qid:k for k in sorted(saved) for _,_,qid,_ in saved[k][2]}
    qp={qid:saved[pg][0] for qid,pg in mapping.items()}
    image={v:qp[k] for k,v in {**ca,**va}.items()}
    assert len(image)==39
    overlap=set(qp[k] for k in ca)&set(qp[k] for k in va)
    drop=sorted(k for k in va if qp[k] in overlap)
    out=dict(qid_to_parent=qp,image_to_parent=image,
             page_to_parent={pg:saved[pg][0] for pg in sorted(saved)},
             cal_qids=list(ca),val_qids=list(va),
             overlapping_parents=sorted(overlap),drop_val_qids=drop,
             keep_val_qids=[q for q in va if q not in drop],
             evidence=dict(method="SHA256(ucsf_document_id); joint unique source and original image via 3 exact question hashes plus matching zero-based original split index",
                           pages=59,question_observations=177,unique_parents=len(set(qp.values())),
                           a_parents=len({saved[k][0] for k in a}),b_parents=len({saved[k][0] for k in b}),
                           cal_parents=len({qp[k] for k in ca}),keep_val_parents=len({qp[k] for k in va if k not in drop}),
                           old_id_sha256=H(enc([sorted(a),sorted(b)])),registry_sha256=H(VA.read_bytes()),
                           mapped_legacy_rows_sha256=H(enc(saved)),cal_val_image_projection_sha256=H(enc([ca,va]))))
    assert len(overlap)==2 and len(set(qp.values()))==52
    save("old_doc_parent.json",enc(out))
    return out
if __name__=="__main__":
    r=crosswalk()
    print(r["drop_val_qids"],len(r['keep_val_qids']),r['evidence']['keep_val_parents'],H(enc(r)))
