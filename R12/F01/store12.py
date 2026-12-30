"""Open the immutable pre-query R11 packets again. Re-encode only the declared extra alternatives."""
from sys12 import *
from design12 import REP
from collections import Counter
import run11e as older
def rootname(co,n):return co+'_'+n
def reopen_co(path,info,p,co,cache):return Pack(readfile(path,info),info,p,co,cache)
def core_names(pl):
 return ['11','12','21','22']+[n for n in pl['layouts']if n.startswith('A22_')and n!='A22_H']
def old_path(tag,j,co,ref):return bankpath(tag,j,tag+'_'+co,ref['sha'])
def old_record(m,j,ob,co,n):
    tag=m.tag;cell=tag+'_'+co
    pl=catalog(tag,co);name,readmode=(n.split('_IP',1)[0],'IP')if n in ['12_IP','21_IP']else(n,'0')
    a=ob['archive'][cell]['files'][name][readmode]
    assert a['layout']==pl['layouts'][name]
    return a
def fetchBF(m,j,ref):
    tag=m.tag;co='rot'
    ent=ref['archive'][tag+'_rot']['files']['BF']['0']
    file=old_path(tag,j,co,ent);raw=readfile(file,ent)
    packet,layout,pos=c.blocks(raw,m.rule,'LS','cuda')
    start,v=packet
    assert layout==[[16,16]]*len(m.rule['price']) and start==ref['s']+ref['N'] and pos==start+ref['rope_delta']
    p=SimpleNamespace(model=m,index=ref['idx'],j=j,src=ref['src'],N=ref['N'],s=ref['s'],delta=ref['rope_delta'],start=start,full=v,blocks=v)
    return p,ent
def cell_folder(st,j,cell):return D/'jobs'/st/'store'/str(j)/cell
def bank_row(st,m,j):
    t0=clock();tag=m.tag;r=devmeta(tag,j)
    p,bf=fetchBF(m,j,r)
    out=dict(tag=tag,j=j,src=p.src,idx=r['idx'],s=p.s,N=p.N,delta=p.delta,ref=FROZEN[old(tag)+f'/i{j:02d}.json'],BF=bf,files={},meta={},rates={},access=[],contraction=contraction(p,'rot'))
    for co in codeclist(tag):
        cell=tag+'_'+co
        pl=catalog(tag,co);folder=cell_folder(st,j,cell)
        if co=='kivi':
            refs,aux=encode(p,co,['22','24','42'],folder,verify=j in [0,24])
        else:
            names=core_names(pl)+(['12_IP','21_IP']if co=='rot'else[])
            refs={n:old_record(m,j,r,co,n)for n in names}
            aux={}
            if tag in 'BQ'and co=='rot':
                ex,aux=encode(p,co,['12','21'],folder,reencode=True)
                for n,y in ex.items():
                    assert aux[n]['ls']==refs[n[:2]]['sha']
                    assert y['bytes']==refs[n[:2]]['bytes']
                refs.update(ex)
            assert refs['22']['sha']==r['archive'][cell]['files']['A22_H']['0']['sha']
            assert len({ref['bytes'] for n,ref in refs.items()if n.startswith('A22_')})==1
            assert refs['12']['bytes']==refs['21']['bytes']
        # Read back all physical columns before binding any question.
        memo={};same={};rates={};ncols=0
        for n,info in refs.items():
            extra=co=='kivi'or n.endswith(('_IPboth','_NORM'))
            file=folder/(info['sha']+'.bin')if extra else old_path(tag,j,co,info)
            sh=reopen_co(file,info,p,co,memo)
            columns=sh.summary();base=sh.blocks()
            for i,pair in enumerate(base):
                for side,col in enumerate(pair):
                    assert col.shape==p.full[i][side].shape and torch.equal(col[:,:,:p.s],p.full[i][side][:,:,:p.s])
                    assert torch.isfinite(col).all()
                    if co=='kivi':
                        stop=p.s+p.N//32*32
                        assert torch.equal(col[:,:,stop:],p.full[i][side][:,:,stop:])
                    if extra and co=='rot' and i not in pl['glob']:
                        assert columns[2*i+side][3]==rates[n[:2]]['columns'][2*i+side][3]
                    if not extra and n.startswith('A22_')and info['layout'][i][side]==2:
                        assert columns[2*i+side][3]==rates['22']['columns'][2*i+side][3]
            if co!='kivi'and n in pl['layouts']:
                initial=r['archive'][cell]['files'][n]
                for switch in ['C','CONST12','CONST1','ZERO']:
                    if switch in initial:assert initial[switch]['sha']==info['sha']
            rates[n]=dict(extra=extra,sha=info['sha'],columns=columns,ratio=info['bytes']/bf['bytes'],effective=16.*info['bytes']/(p.N*sum(pl['price'])),
                         header=info['header'],physical=info['bytes'])
            out['access'].append([n,co,info['sha']])
            del base,sh
        out['files'][co]=refs;out['meta'][co]=aux;out['rates'][co]=rates
        memo.clear()
    out.update(sealed=utc(),peak=torch.cuda.max_memory_allocated(),sec=clock()-t0)
    return out
def bankjob(st,j):return D/'jobs'/st/f'i{j:02d}.pack.json'
def bind(m,j,st):
    k=bankjob(st,j)
    direct(k);e=rd(k);ref=devmeta(m.tag,j)
    assert e['tag']==m.tag and e['src']==ref['src']and e['j']==j and e['idx']==ref['idx']and e['ref']==FROZEN[old(m.tag)+f'/i{j:02d}.json']
    p,bf=fetchBF(m,j,ref);assert bf==e['BF']
    ok=rd(D/'audit/preflight.json')
    def qmeta(index,cal=False):
        assert index==j and not cal;w=legal(m.tag,j,False)
        item=rd(fileok(D/'audit/questions.json',ok['questions']))[j]
        assert key(item)==ok['models'][m.tag]['dev'][j]['questions'] and item['src']==w['src']
        return item['questions']
    oq=x.qmeta;x.qmeta=qmeta
    try:page=older.page_context(m,ref)
    finally:x.qmeta=oq
    page.full=page.blocks=p.full
    if m.tag=='Q':page.grid=torch.as_tensor(ref['image_grid'])
    assert [key(i)for i in page.histories()]==ref['hashes']
    return page,e,hfile(k)
class Bank:
 def __init__(self,st,p,ref,co):
    self.st=st;self.p=p;self.tag=p.model.tag;self.co=co;self.cell=p.model.tag+'_'+co;self.pl=catalog(self.tag,co)
    self.infos=ref['files'][co];self.rates=ref['rates'][co];self.g=self.pl['glob'];self.memo={};self.current={};self.stat=Counter()
    self.folder=cell_folder(st,p.j,self.cell)
 def get(self,n):
    if n not in self.current:
        info=self.infos[n];path=self.folder/(info['sha']+'.bin') if self.rates[n]['extra']else old_path(self.tag,self.p.j,self.co,info)
        self.current[n]=reopen_co(path,info,self.p,self.co,self.memo)
        self.stat['bytes_read']+=info['bytes']
    return self.current[n]
 def clearfiles(self):self.current.clear()
 def charge(self,n):return self.infos[n]['bytes']
 def sets(self,n,d,mask='11',scope='GLOBAL',group=None):
    p=self.get(n);reg=self.g if scope=='GLOBAL'else list(range(len(p.cols)))
    if group is not None:reg=self.pl['groups'][int(group)]
    return [reg if b=='1'else []for b in mask]
 def restored(self,n,g=(1.,1.),mask='11',scope='GLOBAL',group=None):
    sh=self.get(n);idx=self.sets(n,self.pl,mask,scope,group)
    output=[]
    for i,row in enumerate(sh.cols):
        def code(t):
            if i not in idx[t]:return 1.
            b=row[t][-1]
            if g=='FIX':return c.mult(b,row[t][-2])
            if type(g)==dict:return g[t,b]
            return g[t]
        output.append(tuple(sh.col(i,t,code(t))for t in range(2)))
    return output
