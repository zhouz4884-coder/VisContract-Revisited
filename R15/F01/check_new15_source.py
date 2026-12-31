"""Post-lock source-only audit. No model outputs. No selection changes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import binascii,hashlib,json,re,struct,zlib
from pathlib import Path
import pymupdf
import build_new15 as m

def canon(s):
    return re.sub(r'[^a-z0-9]','',str(s).casefold())

def take(x):
    name='train/'+x['uid']+'.json'
    path=m.WORK/'train_blocks'/(x['uid']+'.json')
    entry,past=files[name]
    m.chk(path.resolve()==path,'redirected')
    if not path.is_file():
        raw=m.fetch(m.DOCS,entry[-1],past-1)
        info=struct.unpack_from('<4s5H3I2H',raw)
        off=30+info[9]+info[10]
        m.chk(raw[30:30+info[9]].decode()==name,'member mismatch')
        b=zlib.decompress(raw[off:],-15)
        m.chk(len(b)==entry[9] and binascii.crc32(b)==entry[7],'member integrity')
        m.write(path,b)
    body=path.read_bytes()
    m.chk(len(body)==entry[9] and binascii.crc32(body)==entry[7],'member checksum')
    return json.loads(body)

def get_audit():
    global files
    files=m.read_index()
    manifest=json.loads((m.HERE/'new15_hd_manifest.json').read_bytes())
    goldfile=(m.WORK/'gold_hd.json').read_bytes()
    m.chk(m.sha(goldfile)==manifest['gold'],'score source')
    gold=json.loads(goldfile)
    entries=json.loads(m.source(m.LABEL,m.LABEL,m.LABEL_HASH))
    rows={r['doc']['uid']:r for r in entries}
    with ThreadPoolExecutor(max_workers=6) as pool:
        layouts=list(pool.map(take,gold))
    out=[]
    for g,ref,anno in zip(gold,manifest['rows'],layouts,strict=True):
        uid=g['uid']; j=g['j']; tag=f'i{j:03d}'
        doc=rows[uid]
        source=m.sha(doc['doc']['source'].encode('utf-8'))
        m.chk(source==ref['source']==g['source'] and doc['doc']['page']==1,'source identity')
        m.chk(len(anno['pages'])==1,'layout page count')
        blocks={b['uuid']:b['text'] for b in anno['pages'][0]['blocks']}
        summary=canon(' '.join(blocks.values()))
        with pymupdf.open(m.WORK/'train_pdf'/(uid+'.pdf')) as pdf:
            text=canon(pdf[0].get_text('text'))
            code=canon(' '.join(b[4] for b in pdf[0].get_text('blocks')))
        opts={b['uid']:b for b in doc['questions']}
        packet=(m.WORK/'ready_hd'/(tag+'.json')).read_bytes()
        m.chk(m.sha(packet)==ref['packet']==g['packet'],'question identity')
        questions=json.loads(packet)['questions']
        for i,qid in enumerate(g['ids']):
            q=opts[qid];a=q['answer'][0];k=canon(a)
            m.chk(m.eligible(q) and q['answer']==g['labels'][i] and q['question']==questions[i],'original question')
            fs=[(key,pair) for v in q['block_mapping'] for key,pair in v.items()]
            found=bool(fs) and all(key in blocks for key,_ in fs)
            aspan=canon(' '.join(blocks[key][p[0]:p[1]] for key,p in fs)) if found else ''
            body=canon(' '.join(blocks[key] for key,_ in fs)) if found else ''
            out.append(dict(j=j,turn=i+1,has_mapping=int(bool(fs)),valid_mapping=int(found),
                       span_match=int(bool(k) and k==aspan),
                       mapped_body=int(bool(k) and k in body),source_layout=int(bool(k) and k in summary),
                       source_pdf=int(bool(k) and (k in text or k in code)),
                       source_either=int(bool(k) and (k in text or k in code or k in summary))))
    m.chk(len(out)==192,'coverage')
    counts={k:sum(r[k]for r in out) for k in list(out[0])[2:]}
    report=dict(manifest=m.sha((m.HERE/'new15_hd_manifest.json').read_bytes()),rows=out,
        description='Post-lock diagnostics only. ASCII alphanumerics after casefold. No questions, answers, or data-dependent filtering.',
        count=counts)
    print(counts)
    m.write(m.HERE/'new15_source_check.json',m.jd(report)+b'\n')
if __name__=='__main__':
    get_audit()
