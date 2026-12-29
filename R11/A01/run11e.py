"""Run only after both local and whole-page locks for all 8 conditions."""
from bank11b import *
import archive
import mech11b as mech11,qq10,qq10_8,engine4 as e
from read11 import make,shifts
def page_context(m,ref):
    j=ref['j'];a=W['dev'][j]
    assert ref['src']==a['src']and ref['idx']==a['i']and a['qids']==ref['qids']
    n,s=ref['N'],ref['s'];questions=x.qmeta(j)
    if m.tag=='Q':
        p=qq10.from_archive(m,s,n,ref['rope_delta'],a['src']);p.is_cal=False
        p._first=qq10.suffix(p,questions[0]['q'])
    else:
        import dialog_io
        p=x.Page();p.model=m;p.s=s;p.N=n;p.start=s+n;p.src=a['src'];p.sep=ref['sep'];p.delta=0
        p._first=dialog_io.suffix(m,p.sep,questions[0]['q'])
    p.idx=a['i'];p.j=j;p.qs=questions;p._teacher=ref['teacher']
    assert list(map(key,p.histories()))==ref['hashes']
    return p
class Archive:
    def __init__(self,folder,m,j,cs):
        self.root=Path(folder);self.j=j;self.m=m
        self.ref=rd(self.root/f'i{j:02d}.json');self.p=page_context(m,self.ref)
        self.columns={};self.packs={};self.path={};self.cs=cs
        self.p.full=self.get(cs[0],'BF','0')[0][1]
        self.p.blocks=self.p.full
        if m.tag=='Q':self.p.grid=torch.as_tensor(self.ref['image_grid'])
    def get(self,cell,n,g):
        meta=self.ref['archive'][cell]['files'][n][g]
        sig=(meta['sha'],g if g in ('CONST12','CONST1')else '0')
        if sig not in self.packs:
            loc=location(self.root,self.j,cell,sig[0])
            pk,pos=red(loc,meta,self.m,g,self.columns)
            x.location(self.p,pk,pos)
            self.packs[sig]=pk
        return self.packs[sig],meta
def hash_tensor(y):return H(c.blob(y))
def ids(m,choices):
    return [v['ids']+([m.ends[0]] if v['eos']else[])for v in choices]
def gen(h,m,xs,forced=0):
    """Identical left padding and logical positions. Save actual argmax even on ties."""
    b=len(xs);L=max(map(len,xs));assert not forced or L==forced
    traces=[]
    if m.tag=='Q':
        data=h._start(xs,1,24);cache=m.tr.DynamicCache()
    else:
        h.maxlen=L;h.padding=torch.tensor([L-len(x)for x in xs],device='cuda')
        h.padmask=torch.zeros(b,L,device='cuda',dtype=e.DT);h.padmask.masked_fill_(torch.arange(L,device='cuda')[None,:]<h.padding[:,None],-torch.inf)
        data=torch.tensor([[2]*(L-len(z))+z for z in xs],device='cuda')
        assert h.start+L+24<m.rule['window'];cache=None
    past=0;out=[];stop=torch.tensor(m.ends,device='cuda');done=torch.zeros(b,dtype=torch.bool,device='cuda')
    for j in range(24):
        if m.tag=='Q':z,cache=h._step(data,cache,past,1)
        else:z,cache=h.forward(data,cache,past)
        z=z[:,0];past+=data.size(1)
        if j==0:first=z.clone()
        val,ix=z.topk(2,-1)
        traces.append(torch.cat((ix.float(),val),1))
        data=z.argmax(-1,keepdim=True);out.append(data[:,0]);done|=(data==stop[None]).any(1)
        if done.all():break
    raw=torch.stack(out,1).tolist()
    y=[m.answer(v)for v in raw]
    pairs=torch.stack(traces,1).tolist()
    log=[]
    for cand,seq,r in zip(y,raw,pairs):
        n=len(cand['ids'])+int(cand['eos'])
        log.append(dict(ids=seq[:n],top=[[int(i),int(k),a-b]for i,k,a,b in r[:n]],length=n))
    return first,y,log
q=qq10
def no_hook(p,table,x,limit):
    """Use HF's own attention/cache path, with materialized memory and explicit 3-axis positions."""
    m=p.model;cache=m.tr.DynamicCache()
    assert m.attention['sdpa'] is m.native_op
    for i,(k,v) in enumerate(table):cache.update(k,v,i)
    assert cache.get_seq_length()==p.start
    past=0;seq=[];trace=[]
    ids=torch.tensor([x],device=m.device,dtype=torch.long)
    q._length(p,len(x),limit)
    for step in range(limit):
        length=ids.size(1);start=p.start+p.delta+past
        xyz=torch.arange(start,start+length,device=ids.device).reshape(1,1,-1).expand(3,1,-1)
        mask=torch.ones((1,p.start+past+length),dtype=torch.long,device=ids.device)
        y=m.lm(input_ids=ids,position_ids=xyz,attention_mask=mask,past_key_values=cache,use_cache=True,return_dict=True)
        cache=y.past_key_values;past+=length
        z=m.net.lm_head(y.last_hidden_state[:,-1:]).float()[0,0]
        if step==0:first=z.clone()
        u,j=z.topk(2)
        trace.append(torch.stack([j[0].float(),j[1].float(),u[0]-u[1]]))
        t=z.argmax();seq.append(int(t))
        if seq[-1]in m.ends:break
        ids=t.reshape(1,1)
    return first,q.answer(m,seq),trace,seq

def raw_single(p,blocks,seq,do_answer=True):
    m=p.model
    if m.tag=='Q':
        z,a,top,ids0=no_hook(p,blocks,seq,24 if do_answer else 1)
        assert ids0[:len(a['ids'])]==a['ids']and ((ids0[-1]in m.ends)==a['eos'])
        rec=dict(ids=ids0,top=qq10_8.first_trace(top),length=len(ids0))
        return z,a,rec
    ctrl=x.rows(p,[(p.start,blocks)])
    if not do_answer:return x.ready(ctrl,seq)[0,0],None,None
    z,y,log=gen(ctrl,m,[seq])
    return z[0],y[0],log[0]
def single(p,blocks,plan,read,fold,teacher=None,native=False,profile=False):
    t=clock();x1,x2=p.histories();m=p.model
    if native:
        z1,y1,a=raw_single(p,blocks,x1)
        z2=raw_single(p,blocks,x2,False)[0];own=p.seq(1,y1['text'])
        z3,y2,b=raw_single(p,blocks,own)
        calls=0;audit=[]
    else:
        h=make(p,[(blocks,plan,read)],fold);h.profile=profile
        t1,y1,a=gen(h,m,[x1]);z1=t1[0];y1=y1[0];a=a[0]
        z2=x.ready(h,x2)[0,0];own=p.seq(1,y1['text'])
        t3,y2,b=gen(h,m,[own]);z3=t3[0];y2=y2[0];b=b[0]
        calls=h.calls;audit=h.audit
    ref=(z1,z2)if teacher is None else teacher
    rec=x.outrec(y1,y2,x1,own,x.loss(ref[0],z1),x.loss(ref[1],z2))
    rec.update(sequence=[a,b],sec=clock()-t,layout_calls=calls,profile=audit,sha=[hash_tensor(z)for z in (z1,z2,z3)])
    return rec,(z1,z2)
def armkey(pl,n,g,meta,kind):
    # No-effect controls are aliased only after the uniform 21 checks within this page.
    if g in ('CONST1','CONST12'):mode=g
    elif g in ('C','-C','AVG1','ORACLE')and pl['cert'][n]['global_K1']:mode=g
    else:mode='zero'
    return (kind,meta['sha'],mode)
def uniform(data,pl,fit,prior=False):
    p=data.p;cell=pl['unit'];rot=pl['codec']=='rot'
    fold=fit['all'];bf=[[16,16]]*len(p.full)
    raw,teacher=single(p,p.full,bf,'0',fold,native=True)
    z,_=single(p,p.full,bf,'ZERO',fold,teacher)
    out={'BF':{'0':raw,'ZERO':z}}
    controls={};cache={};probe=p.j in [0,24]
    for n in ['21','12']+[k for k in pl['layouts']if k not in ('12','21')and not k.startswith(('A150','A22'))]:
        plan=pl['layouts'][n];exposed=bool(pl['cert'][n]['global_K1'])
        out[n]={}
        for g in list(dict.fromkeys(pl['reads'][n]+['ZERO'])):
            pk,meta=data.get(cell,n,g if g!='ZERO' else '0')
            native=g in ('0','IP','CONST12')
            k=armkey(pl,n,g,meta,'native'if native else'kernel')
            force=n=='21' or (g in ('ZERO','C')and n in ('11','12','22'))
            if k in cache and not force:
                alias=cache[k];out[n][g]=dict(out[alias[0]][alias[1]],alias=alias)
            else:
                rec,_=single(p,pk[1],plan,g,fold,teacher,native=native,profile=probe and n in ('12','21')and g in ('ZERO','C','-C'))
                out[n][g]=rec;cache.setdefault(k,(n,g))
        zero=out[n]['ZERO'];nat=out[n]['0']
        ok=exposed or (out[n]['C']['sha']==zero['sha']and all(out[n]['C'][k]==zero[k]for k in ('first','own','hist')))
        if not ok:raise ValueError(('unexpected control response',n,p.j))
        controls[n]=dict(exposed=exposed,inactive_match=ok,native_match=all(nat[k]==zero[k]for k in ('first','own','hist')),
                    native_logit=nat['sha']==zero['sha'],zero_kl=zero['kl'])
        if n=='21':
            for g in ('AVG1','-C','ORACLE'):assert out[n][g]['sha']==zero['sha']
    return dict(answers=out,controls=controls)
def mechanism(data,pl,extra=False):
    p=data.p;packets={};files={}
    for n in ('12','21'):
        packets[n]={};files[n]={}
        for g in ('ls','ip'):
            pk,meta=data.get(pl['unit'],n,'0'if g=='ls'else'IP')
            packets[n][g]=pk;files[n][g]=meta
    r=mech11.run_page(p,packets,audit=p.j in (0,1,24,25)or extra)
    return dict(files=files,mech=r)

def arm_iter(pl,panel):
    z=pl['panels'][panel]
    return [(n,m)for n in [z['H']]+z['K']+z['V']for m in pl['reads'][n]]
def pbatch(data,pl,fit,panel,width=10):
    p=data.p;cell=pl['unit'];m=p.model
    # Same fixed width, identical L and left-padding convention in all blocks. Spare last row fixes width.
    names=arm_iter(pl,panel)
    refs={'BF':(p.full,[[16,16]]*len(p.full),'0')}
    for n,g in names:
        pk,_=data.get(cell,n,g)
        refs[n+'/'+g]=(pk[1],pl['layouts'][n],g)
    x1,x2=p.histories()
    stack=[];first={};more={};kl={};ans={};seq={};order=[];times=[]
    t=clock()
    for lo in range(0,len(names),width-3):
        tags=['BF']+[k+'/'+v for k,v in names[lo:lo+width-3]]
        tags+=['BF']*(width-len(tags));order.append(tags)
        ctrl=make(p,[refs[q]for q in tags],fit['all'])
        logits,y,traces=gen(ctrl,m,[x1]*width);b=x.ready(ctrl,x2)[:,0]
        assert y[0]==y[-1] and torch.equal(logits[0],logits[-1]) and torch.equal(b[0],b[-1])
        v,w=x.loss(logits[:1],logits).tolist(),x.loss(b[:1],b).tolist()
        for i,(a,z)in enumerate(zip(tags,y)):
            if a in first:
                assert first[a]==z and traces[i]==seq[a]
                continue
            first[a]=z;more[a]=p.seq(1,z['text']);kl[a]=[v[i],w[i]];seq[a]=traces[i]
        del ctrl
    t1=clock();wide=max(more,key=lambda q:len(more[q]))
    for tags in order:
        ctrl=make(p,[refs[q]for q in tags],fit['all'])
        seqs=[more[q]for q in tags];seqs[-1]=more[wide]
        z,y,b2=gen(ctrl,m,seqs,len(more[wide]))
        assert y[0]==y[-2]and torch.equal(z[0],z[-2])
        for i,a in enumerate(tags[:-1]):
            rec=x.outrec(first[a],y[i],x1,more[a],*kl[a])
            rec['sequence']=[seq[a],b2[i]]
            assert a not in ans or ans[a]==rec
            ans[a]=rec
        del ctrl
    t2=clock()
    for n in pl['panels'][panel]['V']+[pl['panels'][panel]['H']]:
        assert ans[n+'/C']==ans[n+'/0'],('inactive C',cell,n,p.j)
    return dict(batch=width,n=len(order),order=order,first_s=t1-t,own_s=t2-t1,common_lengths=list(map(len,(x1,x2,more[wide]))),answers=ans)
def psingle(data,pl,fit,panel,j,mode='full'):
    p=data.p;cell=pl['unit'];names=arm_iter(pl,panel);ans={}
    k0=pl['panels'][panel]['H']
    bf=[[16,16]]*len(p.full)
    yy,teacher=single(p,p.full,bf,'0',fit['all'])
    ans['BF']=yy
    for n,g in names:
        if mode=='main' and g not in ['0','C']and j not in (0,1,2,3,24,25,26,27):continue
        if mode=='extra'and(g in ['0','C']or j in (0,1,2,3,24,25,26,27)):continue
        pk,ref=data.get(cell,n,g)
        if g=='C'and not pl['cert'][n]['global_K1']and j not in (0,1,24,25):
            u=dict(ans[n+'/0'],alias=n+'/0',sec=0.)
        else:
            u,_=single(p,pk[1],pl['layouts'][n],g,fit['all'],teacher)
            # The unquantized reference, not the candidate itself, is required for KL.
            assert teacher is not None
        ans[n+'/'+g]=u
        if g=='C'and not pl['cert'][n]['global_K1']:
            assert u['sha']==ans[n+'/0']['sha'] and all(u[k]==ans[n+'/0'][k]for k in ('first','own','hist'))
    return dict(answers=ans,batch=1,count=len(ans),mode=mode)
def fullpage(d,tag,bank,j,cs,op,panels,pmode):
    rt=clock();t0=clock();data=Archive(bank,loadmodel,j,cs);p=data.p;details={}
    for cell in cs:
        pl,fit=cf[cell]
        fold=fit['all'];t=clock();raw={}
        if 'u'in op:raw['uniform']=uniform(data,pl,fit)
        if 'm'in op and pl['codec']=='rot':
            raw['intervention']=mechanism(data,pl)
            if 'uniform'in raw:
                raw['match']={}
                for n in ['12','21']:
                    direct=raw['intervention']['mech']['layouts'][n]['answers']
                    for g,h in [('0','native0'),('IP','native1')]:
                        x0=raw['uniform']['answers'][n][g]
                        same=all(direct[h][i]==x0[i]for i in ('first','own'))
                        raw['match'][n+g]=same
                        assert same,('solo mismatch',n,g,j)
        for panel in panels:
            if 'b'in op:raw[panel+'_batch']=pbatch(data,pl,fit,panel,10)
            if 's'in op:raw[panel+'_single']=psingle(data,pl,fit,panel,j,pmode)
        raw.update(sec=clock()-t,peak=torch.cuda.max_memory_allocated())
        details[cell]=raw
        # Spare the next codec the previous one's allocations.
        data.columns.clear();data.packs.clear()
    rec=dict(j=j,tag=tag,idx=p.idx,src=p.src,history=data.ref['hashes'],qids=data.ref['qids'],N=p.N,s=p.s,rope_delta=p.delta,
              entries=details,archive=digest(Path(bank)/f'i{j:02d}.json'),sec=clock()-rt,peak=torch.cuda.max_memory_allocated())
    return rec
@torch.no_grad()
def run_all(job,tag,bank,op,codec='all',lo='0',hi='48',panels='A150+A22',pmode='full'):
    global loadmodel,cf
    local,full=enter();d=Path(job);d.mkdir()
    cs=[tag+'_'+v for v in worktag(tag)if codec in ('all',v)]
    assert cs
    cf={cell:config(cell)for cell in cs}
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
    loadmodel=x.make_model(tag)
    if tag!='Q':archive.strip(loadmodel)
    stamp=rd(Path(bank)/'env.json')
    assert stamp['proof']==digest('predictions.full.lock.json')and stamp['tag']==tag
    write(d/'env.json',dict(**make_env(loadmodel),bank=bank,source=digest(Path(bank)/'env.json'),op=op,order=ORDER,range=[lo,hi]))
    for j in ORDER[int(lo):int(hi)]:
        torch.cuda.reset_peak_memory_stats()
        rec=fullpage(d,tag,bank,j,cs,op,panels.split('+'),pmode)
        write(d/f'i{j:02d}.json',rec)
        print(j,rec['idx'],round(rec['sec'],2),rec['peak']>>20,flush=True)
        if j==25:print('4-page pilot ok',flush=True)
    print('completed',job)
if __name__=='__main__':run_all(*sys.argv[1:])