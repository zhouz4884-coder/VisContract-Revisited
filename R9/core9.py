"""R9 data provenance, immutable archived input, pricing, solver interfaces."""
from pathlib import Path
import hashlib,json,sys,math,os,time,itertools
from types import SimpleNamespace
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def digest(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as s:
        while b:=s.read(1<<20):h.update(b)
    return h.hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def identity(x):return hashlib.sha256(canon(x).encode()).hexdigest()
def write(path,x):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists()
    t=p.with_suffix(p.suffix+'.part')
    with t.open('x',encoding='utf8')as f:f.write(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    t.rename(p)
def tables():
    ret={}
    for kind in ('N','X','C','D','W'):
        group=[]
        for i,j in [(0,0),(1,0),(0,1),(1,1)]:
            a=[[1,1]for _ in range(15)];a[9]=[1,1]if(kind=='D'or(kind=='C'and j))else[2,2]
            a[13]=[2,2]
            if kind=='W':a[13]=[1,1];a[i]=[2,2]
            elif i:
                if kind=='X':a[12],a[13]=a[13],a[12]
                else:a[12]=a[13]=[2,1]
            a[14]=[[5,3],[3,5]][j] if kind=='X'else [[4,4],[5,5]][j]
            group.append(a)
        ret[kind]=group
    return ret
TABLES=tables()
SPLIT=read(P/'split.json');BASE=read(P/'cal0.json')
def anchors(tag,cap):return BASE[tag][str(cap)]['joint_rate']
def menus(c):
    out=[]
    for i,(k,v)in enumerate(c):
        a=set((k+x,v+y) for x,y in itertools.product((-1,0,1),repeat=2)if 1<=k+x<=5 and 1<=v+y<=5)
        if len(c)==15:a.update(tuple(q[i])for name in ('N','X','C')for q in TABLES[name])
        out.append(sorted(a))
    return out
def units(prices,layout):
    return sum((p//min(prices))*sum(a)for p,a in zip(prices,layout))
def bill(prior,layout,N,s):
    p=prior['price'];h=prior['heads'];n=len(p)
    assert len(layout)==n
    overhead=4*(8+prior['n']+n*5)+s*sum(p)
    return overhead+sum(N*b if tuple(x)==(16,16)else N*b*sum(x)//32+b+4*h*N for x,b in zip(layout,p))
assert TABLES['N'][0]==anchors('B',54) and TABLES['N'][2]==anchors('B',58) and TABLES['N'][1]==BASE['B']['54']['response']
class Page:
    def __init__(self,m,idx,src,qs):
        self.model=m;self.idx=idx;self.src=src;self.qs=qs
        self._memo={};self._variants={};self._prep={};self._teacher=None
    def seq(self,turn,answer=None):
        import dialog_io as dc
        if turn==0:return self._first
        assert turn==1 and answer!=None
        x=dc.suffix(self.model,self.sep,self.qs[0]['q'],answer,self.qs[1]['q'])
        assert self.start+len(x)+24<self.model.rule['window']
        return x
    def teacher(self):return self._teacher
    def histories(self):return [self.seq(0),self.seq(1,self.teacher()[0]['text'])]
    def kv(self,i,action):
        import torch,quant
        pair=[]
        for side,b in enumerate(action):
            x=self.full[i][side]
            if b==16:pair.append(x);continue
            assert 1<=b<=6
            if (i,side,b)not in self._variants:
                if (i,side)not in self._prep:self._prep[i,side]=quant.prepare(x[:,:,self.s:],i,side)
                decoder=quant.encode(self._prep[i,side],i,side,b)
                self._variants[i,side,b]=torch.cat((x[:,:,:self.s],decoder),2)
            pair.append(self._variants[i,side,b])
        return tuple(pair)
    def layout(self,plan):
        return self.full if plan is None else [self.kv(i,z)for i,z in enumerate(plan)]
    def bank(self,name):
        import archive
        if name=='full'and hasattr(self,'full'):return self.full
        if name in self._memo:return self._memo[name]
        f=self.folder/(name+'.bin');assert digest(f)==self.meta['storage'][name]['sha']
        start,blocks=archive.parse(self.model,f.read_bytes())
        assert start==self.s+self.N
        self._memo[name]=blocks;return blocks
    def packet(self,plan):
        import low_archive as ar
        p=SimpleNamespace(model=self.model,blocks=self.full,position_rank=2,n=self.N,start=self.start,end=self.start,idx=[self.s])
        return ar.encode(p,list(range(self.N)),[[self.N,*u]for u in plan],{})[0]
    def archive(self,plan,path):
        from low_archive import parse
        import torch
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        blob=self.packet(plan)
        assert len(blob)==bill(self.model.rule,plan,self.N,self.s)
        with path.open('xb')as f:f.write(blob)
        start,other=parse(self.model,path.read_bytes())
        assert start==self.start and all(torch.equal(a,b)for pair,copy in zip(self.layout(plan),other) for a,b in zip(pair,copy))
        return dict(bytes=len(blob),sha=digest(path),layout=identity(plan))
def pages(m,part='dev'):
    import engine4 as e,torch
    tag=m.tag
    if part=='cal':
        with torch.no_grad():
            for i,r in enumerate(e.iterate('dev',0,12)):
                u=SPLIT['calibration'][tag][i];assert r['source']==u['src']and r['qid']==u['qid']
                p=Page(m,i,r['source'],[dict(id=r['qid'],q=r['prompt'])])
                a=m.capture(r);a.check()
                p.full=a.blocks[:len(m.rule['price'])];p.s=int(a.idx[0]);p.N=a.n;p.start=a.start
                assert p.s+p.N==p.start==a.end
                p._first=a.suffix[0].tolist();p._teacher=e.Read(a,[[]]).generate()[1]
                p.div=None;p.meta={'cal':u}
                assert min(4,len(p._teacher[0]['ids'])+int(p._teacher[0]['eos']))==u['T']
                assert len(p._first)+u['T']-1==u['length']
                yield p
        return
    import dialog_io as dc
    docs=read('dialog96.json')
    bank=Path('../R8/Bank'+tag);answers=Path('../R8/Talk'+tag)
    assert digest(bank/'env.json')==SPLIT['receipts'][tag]['bank']and digest(answers/'env.json')==SPLIT['receipts'][tag]['talk']
    for i in (SPLIT[part]if isinstance(part,str)else part):
        d=docs[i];row=read(bank/f'i{i:04d}.json')
        assert d['sha']==row['src']==SPLIT['parents'][str(i)]['sha']
        p=Page(m,i,d['sha'],d['qs']);p.meta=row;p.N=row['N'];p.s=row['s'];p.start=p.N+p.s;p.sep=row['sep'];p.div=row['order']
        p.folder=bank/f'p{i:04d}'
        p.full=p.bank('full')
        p._first=dc.suffix(m,p.sep,p.qs[0]['q'])
        a=read(answers/f'i{i:04d}.json')
        assert a['src']==p.src and a['qids']==row['qids']==[q['id']for q in p.qs]
        p._teacher=[a['answers']['full'][k]['y']for k in ('first','own')]
        assert all(len(z)+p.start+24<m.rule['window']for z in p.histories())
        yield p
def stamp(m,file):
    return dict(**m.env,script=digest(file),core=digest(__file__),split=digest('split.json'),base=digest('cal0.json'),args=sys.argv)
def cuda():
    import torch
    torch.cuda.synchronize();return time.perf_counter()
