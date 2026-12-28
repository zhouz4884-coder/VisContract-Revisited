"""Native messages only. First answer is the model's own decoded text. No labels here."""
from pathlib import Path
import io,json,hashlib,zipfile
from PIL import Image
import torch
NOTE='\nAnswer with the shortest answer supported by the document. Output only the answer.'
def cases(stem='dialog96',lo=0,hi=None):
    docs=json.loads(Path(stem+'.json').read_bytes())
    with zipfile.ZipFile(stem+'.zip')as z:
        meta=json.loads(z.read('index.json'))
        for j in range(lo,len(docs)if hi is None else hi):
            r=docs[j];m=meta[r['index']]
            blob=z.read(str(r['id'])+'.jpg')
            assert m['sha']==r['sha']==hashlib.sha256(blob).hexdigest()and r['id']==m['id']and len(r['qs'])==2
            yield j,r['sha'],Image.open(io.BytesIO(blob)).convert('RGB'),r['qs']
def turns(q1,answer=None,q2=None):
    items=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q1+NOTE)])]
    if q2 is not None:
        items.extend([dict(role='assistant',content=answer),dict(role='user',content=[dict(type='text',text=q2+NOTE)])])
    return items
def prompt(m,q1,answer=None,q2=None):
    return m.proc.apply_chat_template(turns(q1,answer,q2),tokenize=False,add_generation_prompt=True)
def tokens(m,q1,answer=None,q2=None):
    raw=prompt(m,q1,answer,q2);t=m.tt(raw,add_special_tokens=False).input_ids
    assert t.count(m.marker)==1
    return t[t.index(m.marker)+1:]
def bridge(m,first,q1):
    row=tokens(m,q1)
    assert first[-len(row):]==row,('processor vs tokenizer',len(first),len(row))
    return first[:-len(row)]
def suffix(m,sep,q1,answer=None,q2=None):
    return sep+tokens(m,q1,answer,q2)
def native(m,im,q1,answer=None,q2=None):
    raw=prompt(m,q1,answer,q2)
    z=m.proc(text=[raw],images=[im],return_tensors='pt')
    from engine4 import DT
    f={k:v.to('cuda',DT)if v.is_floating_point()else v.cuda()for k,v in z.items()if torch.is_tensor(v)and k!='token_type_ids'}
    ids=f['input_ids'][0];end=1+int((ids==m.marker).nonzero().max())
    assert f['attention_mask'].all()and ids.size(0)+24<m.rule['window']
    return f,end
def check(m,image,first,q1,q2,answer='94617'):
    sep=bridge(m,first,q1)
    f,end=native(m,image,q1,answer,q2)
    s=suffix(m,sep,q1,answer,q2)
    assert s==f['input_ids'][0,end:].tolist()
    return sep