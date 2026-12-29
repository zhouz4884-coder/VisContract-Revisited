from pathlib import Path
import hashlib,json,time,sys,os,io,zipfile
from types import SimpleNamespace
P=Path(__file__).resolve().parent
def digest(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def H(data):return hashlib.sha256(data).hexdigest()
def key(o):return H(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
def rd(p):return json.loads(Path(p).read_bytes())
def write(p,obj):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);assert not p.exists(),p
    t=p.with_name(p.name+'.part')
    with t.open('x',encoding='utf8')as f:json.dump(obj,f,allow_nan=False,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item())
    t.rename(p)
def safe(name):
    p=P.parent/name
    assert p.resolve(strict=True)==p and p.is_file(),p
    return p
def check(n,rows):
    return rows[n] if 0<=n<len(rows) else (_ for _ in ()).throw(IndexError(n))
W=rd(P/'allow10.json')
def clock():
    import torch
    torch.cuda.synchronize();return time.monotonic()
def cpu_image(f,i,sha):
    from PIL import Image
    with zipfile.ZipFile(safe(f))as z:
        data=z.read(f'{int(i)}.jpg');assert H(data)==sha
    return Image.open(io.BytesIO(data)).convert('RGB')
def image(j,cal=False):
    v=check(j,W['cal' if cal else 'dev'])
    if cal:
        row=rd(safe('R5/doc_ring96.json'))[j]
        return cpu_image('R5/doc_ring96.zip',row['id'],v['src'])
    return cpu_image('R8/dialog96.zip',v['i'],v['src'])
def qmeta(j,cal=False):
    v=check(j,W['cal' if cal else 'dev'])
    x=rd(safe('R5/doc_ring96.json'if cal else'R8/dialog96.json'))[v['i']]
    assert x['sha']==v['src']and [q['id']for q in x['qs']]==([v['qid']]if cal else v['qids'])
    return x['qs']
class Page:
    def seq(self,turn,answer=None):
        if not turn:return self._first
        import dialog_io
        a=dialog_io.suffix(self.model,self.sep,self.qs[0]['q'],answer,self.qs[1]['q'])
        assert len(a)+self.start+24<self.model.rule['window']
        return a
    def histories(self):return [self.seq(0),self.seq(1,self._teacher[0]['text'])]
    def teacher(self):return self._teacher
def base(m,j):
    import archive
    info=check(j,W['dev']);ix=info['i'];tag=m.tag;assert tag in 'BENM'
    name='R8/Bank'+tag
    src=safe(f'{name}/p{ix:04d}/full.bin')
    row=rd(safe(f'{name}/i{ix:04d}.json'));p=Page()
    assert row['src']==info['src']and row['index']==ix
    assert digest(src)==row['storage']['full']['sha']
    p.start,p.full=archive.parse(m,src.read_bytes());p.N=row['N'];p.s=row['s']
    assert p.start==p.N+p.s
    p.model=m;p.idx=ix;p.src=info['src'];p.j=j;p.delta=0
    return p
def enrich(p):
    import dialog_io
    j=p.j;tag=p.model.tag;ix=p.idx
    q=check(j,W['dev']);p.qs=qmeta(j)
    p.meta=rd(safe(f'R8/Bank{tag}/i{ix:04d}.json'))
    row=rd(safe(f'R8/Talk{tag}/i{ix:04d}.json'))
    assert row['src']==p.src and row['qids']==p.meta['qids']==q['qids']
    p.sep=p.meta['sep'];p._first=dialog_io.suffix(p.model,p.sep,p.qs[0]['q'])
    p._teacher=[row['answers']['full'][k]['y']for k in ('first','own')]
    assert all(len(x)+p.start+24<p.model.rule['window']for x in p.histories())
    return p
def calpage(m,j):
    import engine4 as e
    u=W['spec'][m.tag]['cal'][j]
    q=qmeta(j,True);sample=dict(image=image(j,True),prompt=q[0]['q'],style='doc',source=u['src'],qid=u['qid'])
    a=m.capture(sample);a.check();p=Page();p.model=m;p.src=u['src'];p.idx=j;p.j=j;p.qs=q
    p.full=a.blocks[:len(m.rule['price'])];p.s=int(a.idx[0]);p.N=a.n;p.start=a.start;p.delta=0
    assert p.start==p.s+p.N==a.end
    p._first=a.suffix[0].tolist();p._teacher=e.Read(a,[[]]).generate()[1]
    ans=p._teacher[0];T=min(4,len(ans['ids'])+int(ans['eos']))
    assert T==u['T']and len(p._first)+T-1==u['length']
    return p
def col(batch,tag,rate):
    return batch['spec'][tag]['initial'][str(rate)]
def make_model(tag):
    if tag=='Q':
        import qq10
        return qq10.load()
    import engine4
    m=engine4.Model(tag);assert m.rule==W['spec'][tag]['rule']
    return m
def stamp(m):
    import torch,transformers,platform
    return dict(tag=m.tag,env=getattr(m,'env',{}),torch=torch.__version__,transformers=transformers.__version__,
        gpu=str(torch.cuda.get_device_properties(0).uuid),argv=sys.argv,allow=digest('allow10.json'),lock=digest('protocol.lock.json'),python=platform.python_version())