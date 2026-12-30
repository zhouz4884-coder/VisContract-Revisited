"""Restricted R13 reader, intentionally reuses immutable R12 code and the original allow list."""
import os,sys,time,hashlib,json,math,re
from pathlib import Path
from types import SimpleNamespace
import torch
import guard12 as G
Z=Path(__file__).resolve().parent
assert __debug__ and Z.parent.name=='R13' and G.D==Z.parents[1]/'R12'/'F01'
assert G.hfile(G.D/'execution.lock.json')=='52d38d688b4e3d7b50398e528601558db047b8dcb21bf355fc1082953124030a'
PREF=G.rd(G.fileok(G.D/'audit/preflight.json','9ef3c956799c23cbd184a9cdbb3e01cdd8a4d5e55d3363fc2f973f95288ddd2a'))
GATE=G.rd(G.fileok(G.D/'P1.gate.json','840f52d756666134dd34fc893d485b012e1b66a55384d483b0fe84b5228fa50f'))
import freeze12
tables=freeze12.execution()
import routing12c as r
from store12 import cal11,older,x,c
from routing12c import baseline
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(f,v):
    f=Path(f);assert f.resolve()==f and f.is_relative_to(Z)
    f.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda x:x.item()).encode()
    tmp=f.with_name(f.name+'.'+str(os.getpid())+'.part')
    with tmp.open('xb') as o:o.write(b)
    os.link(tmp,f)
    tmp.unlink()
    return hashlib.sha256(b).hexdigest()
def stamp():
    return {f.name:sha(f) for f in Z.glob('*.py')}
def env(tag):
    m,meta=r.setup(tag)
    meta.update(versions=stamp(),allow=G.W_HASH,argv=sys.argv)
    print('loaded',tag,meta['device'],meta['transformers'],flush=True)
    return m,meta

def cal_page(m,j):
    ref=G.calmeta(m.tag,j)
    p,seq,T,z,cap=cal11.get(m,j)
    assert G.key(seq)==ref['history'] and ref['src']==p.src and T==ref['T']
    assert list(seq[:len(seq)-T+1])==list(p._first)
    assert p.N==ref['N'] and p.s==ref['s'] and len(z)==T
    if m.tag=='Q':p.n=p.N;p.blocks=p.full
    return p,seq,T,z,cap

def open_page(m,j,cal):
    tag=m.tag;cell=tag+'_rot';tbl=tables[cell];w=G.legal(tag,j,cal)
    if cal:
        p,seq,T,z,cap=cal_page(m,j)
        base=(G.D/G.rd(G.D/'calibration.lock.json')['cells'][cell]['file']).parent
        raw=G.rd(G.fileok(base/f'i{j:02d}.json',tbl['pages'][j]))
        assert raw['src']==w['src']
        def get(n):
            inf=raw['archive'][n]
            return r.Pack(r.readfile(base/'store'/str(j)/(inf['sha']+'.bin'),inf),inf,p,'rot')
        histories=[list(p._first)]
        old=None
    else:
        st=GATE['primary'][tag][str(j)]
        old=G.rd(G.fileok(G.D/'jobs'/st/f'i{j:02d}.json',GATE['source_sha'][tag][str(j)]))
        p,bank,h=r.bind(m,j,st)
        assert old['archive']==h and old['src']==w['src']
        bk=r.Bank(st,p,bank,'rot');get=bk.get
        histories=p.histories()
    pl=r.catalog(tag,'rot');fit=r.policy(tbl);glob=pl['glob']
    assert p.start==p.s+p.N and len(p.full)==len(pl['price'])
    sets=(glob,glob)
    packs={};raws={};receipt={}
    for n in ['12','21','22']:
        sh=get(n)
        assert sh.meta['layout']==pl['layouts'][n]
        packs[n]=sh.blocks(sets,[fit[t,int(b)] for t,b in enumerate(n)])
        receipt[n]=[sh.meta['bytes'],sh.meta['sha']]
        raws[n]=sh
    assert receipt['12'][0]==receipt['21'][0]
    mu=[];stats=[];eq=[];s=p.s;e=p.start
    for i,full in enumerate(p.full):
        for t,name in [(0,'21'),(1,'12')]:
            a=raws[name].cols[i][t]; b=raws['22'].cols[i][t]
            assert a[0]==b[0]
            eq.append((packs[name][i][t]==packs['22'][i][t]).all())
            _,buf,h,d,bit=b
            center=torch.frombuffer(bytearray(buf[2*s*h*d:2*(s+1)*h*d]),dtype=torch.bfloat16).view(h,d).cuda()
            if t==1:mu.append(center)
            if cal:
                for bits,layout in [(2,'22'),(1,'12' if t==0 else '21')]:
                    cc=raws[layout].cols[i][t][1]
                    assert cc[2*s*h*d:2*(s+1)*h*d]==buf[2*s*h*d:2*(s+1)*h*d]
                    unscaled=raws[layout].col(i,t)
                    u=full[t][0,:,s:e].double()-center[:,None,:]
                    v=unscaled[0,:,s:e].double()-center[:,None,:]
                    stats.append(torch.stack([u.new_tensor(b)for b in [i,t,bits,int(i in glob),u.numel(),fit[t,bits]]]+[(u*u).sum(),(u*v).sum(),(v*v).sum()]))
    assert torch.stack(eq).all().item()
    return SimpleNamespace(m=m,p=p,j=j,cell=cell,pl=pl,old=old,fit=fit,glob=glob,cal=cal,
        receipt=receipt,mu=mu,packs=packs,histories=histories,stats=torch.stack(stats).tolist() if stats else [],
        expected=(seq,T,z,cap) if cal else None)

def capture(d):
    p=d.p
    if d.cal:
        seq,T,z,cap=d.expected
        y,caps=x.watch(p,seq,T,allread=True)
        assert torch.equal(y,z) and all(torch.equal(u,v) for i in cap for u,v in zip(caps[i],cap[i]))
        # First answer prediction: exactly the prompt rows, no subsequent teacher tokens.
        views=[x.watch(p,d.histories[0],1,allread=True)]
    else:views=[x.watch(p,h,1,allread=True) for h in d.histories]
    for y,k in views:assert list(k)==list(range(len(d.pl['owner'])))
    return views

@torch.no_grad()
def pre(tag,label,count):
    path=Z/label/tag;assert not path.exists()
    m,meta=env(tag)
    write(path/'env.json',meta)
    for j in range(int(count)):
        t=r.clock();torch.cuda.reset_peak_memory_stats()
        d=open_page(m,j,True)
        y,caps=capture(d)[0]
        sample={i:[list(z.shape) for z in cap]for i,cap in caps.items()}
        delta=float((d.expected[2][0].float()-y[0].float()).abs().max())
        seconds=r.clock()-t
        write(path/f'c{j:02d}.json',dict(stats=d.stats,shapes=sample,sec=seconds,peak=torch.cuda.max_memory_allocated(),receipt=d.receipt,first_delta=delta))
        print('CAL',tag,j,d.p.s,d.p.N,len(caps),sample[0],round(seconds,3),delta,flush=True)
        del d,y,caps
if __name__=='__main__':pre(*sys.argv[1:])
