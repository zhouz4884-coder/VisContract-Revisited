"""Fixed-evidence interventions. Observation files are kept separate from truth."""
from readops import *
import itertools,collections
def select(data,idx):return [data[k]for k in idx]
def sig(t):return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def answer(z):return z[0] if type(z)==tuple else z
def match(a,b):
    return all((ai['tokens']==bi['tokens']and ai['scores']==bi['scores']and ai['stopped']==bi['stopped']) for ai,bi in zip(a,b,strict=True))
def branch(row,tag,arm,r,w,ans):
    return dict(pid=row['pid'],r=r,w=w,arm=arm,model=tag,template=row['style'],**ans)
def measure(e,x,arms,sel,check=False,record=True):
    start=time.monotonic();mode=x['style'];m=e.m
    assert '00'in arms and '11'in arms
    direct=(mode=='boxquery');natural=(mode=='natural')
    n=6
    ro=[read_order(x,i)for i in range(n)];wo=[write_order(x,i)for i in range(n)]
    reader=render(m,x,ro,'r',direct)
    writer=render(m,x,wo,'w',direct)
    d=reader
    assert d.q==writer.q and d.n==writer.n and d.slots==writer.slots
    assert d.p0==writer.p0 and d.v0==writer.v0
    assert torch.equal(d.pre[:,d.v0:],writer.pre[:,d.v0:])
    a=d.v0;code=sum(d.slots,[]);focus=x['focus'];fpos=d.slots[focus]
    rest=[j for j in code if j not in fpos]
    ctrl=d.slots[focus-3]
    if natural:
        record=False
    source=e.encode(writer)
    rope=e.rope
    live=e.encode(reader)
    assert e.rope==rope
    liveend=sub(live,slice(a,None));writeend=sub(source,slice(a,None))
    signature=digest_bytes=dump([reader.signature,writer.signature,sel['layer']])
    checks=dict(prefix=hashlib.sha256(signature.encode()).hexdigest(),span=[d.p0,a,d.n],
                 code=d.slots,q_length=list(map(len,d.q)),rope=rope,
                 segment=None,sham=None,patches={},layer=sel['layer'])
    cap={};op=capture(d,sel['layer'],cap)if record else None
    native,refz=e.ask(live,op,return_z=True)
    e.o=writer
    wnat,_=e.ask(source)
    e.o=reader
    same,_=transplant(live,live,code)
    local='induce'in arms
    testlog=[]
    identity,zz=e.ask(same,edit(reader,live,sel,'same',0,testlog)if local else None,return_z=True)
    assert gap(live,same)==0 and torch.equal(zz,refz) and match(native,identity)
    checks['sham']=0
    del zz,same
    if 'monolithic'in arms:
        unchanged=[]
        for question in d.q:
            seq=torch.cat((d.pre,d.pre.new_tensor([question]*6)),1)
            unchanged.append(e.generate(seq,None,24))
        per_full=[{k:[u[k][j]for u in unchanged] for k in ('answers','tokens','stopped')} for j in range(6)]
        for t in per_full:t['scores']=None
    if check:
        combo=fan(live,3)if not natural else None
        if combo:
            qbatch=torch.tensor(d.q,device='cuda').repeat(n,1)
            h,_=e.step(qbatch,combo)
            original=e.logits(h)
            checks['q_rechunk_gap']=float((original-refz).abs().max())
            checks['q_rechunk_top_changes']=int((original.argmax(1)!=refz.argmax(1)).sum())
        del combo
    per_r={'00':native,'self':identity,'exact':identity}
    if 'monolithic'in arms:per_r['monolithic']=per_full
    if 'isolated'in arms or 'anchor0'in arms:
        isolated=e.encode(reader,blocked=True)
        compare=e.encode(writer,blocked=True)
        # Same batch index, same second table, first table permuted independently.
        assert gap(sub(isolated,slice(a,None)),sub(compare,slice(a,None)))==0.
        checks['isolated_leak']=0
        e.o=reader
        per_r['isolated']=answer(e.ask(isolated))
    if 'segment'in arms:
        assert not d.ext
        seg=e.encode(reader,segment=True)
        checks['segment']=gap(live,seg)
        per_r['segment']=answer(e.ask(seg))
        del seg
    if 'erase'in arms:
        rem,_=transplant(live,isolated,code)
        per_r['erase']=answer(e.ask(rem))
        del rem
    if 'directback'in arms:
        reinst,_=transplant(isolated,live,code)
        per_r['directback']=answer(e.ask(reinst))
        del reinst
    if 'fixctrl'in arms:
        ctrlwr=render(m,x,[altctrl(x,j)for j in range(n)],'w',direct)
        assert torch.equal(ctrlwr.pre[:,a:],d.pre[:,a:]) and ctrlwr.n==d.n
        alt=e.encode(ctrlwr);e.o=reader
    per_w={'Wnative':wnat}
    observations=[];actual=[];motion=collections.defaultdict(list);actlog=collections.defaultdict(list)
    for r in range(6):
        read=take(live,[r]*6)
        full=join(sub(read,slice(0,a)),writeend)
        traces={}
        for label in arms:
            e.o=reader
            fop=None;norm=None;tmp=None;data=None
            if label in per_r:ans=[per_r[label][r]]*6
            elif label in per_w:ans=per_w[label]
            else:
                if label=='10' or label.startswith('block'):
                    data,norm=transplant(read,source,fpos)
                    if label=='10' and record:fop=capture(reader,sel['layer'],traces)
                    if label.startswith('block'):fop=edit(reader,read,sel,label,r,actlog[label])
                elif label=='01':data,norm=transplant(read,source,rest)
                elif label=='11':data,norm=transplant(read,source,code)
                elif label=='V':data,norm=transplant(read,source,code,1)
                elif label=='Vone':data,norm=transplant(read,source,fpos,1)
                elif label=='control':data,norm=transplant(read,source,ctrl)
                elif label=='norm':data,norm=transplant(read,live,fpos,normref=source)
                elif label=='full':data=full
                elif label=='full_repair':data,norm=transplant(full,read,code)
                elif label=='full_ctrl':
                    # Equal number of unrelated cache positions in the same second segment.
                    slots=[j for j in range(a,d.n)if j not in code]
                    assert len(slots)>=len(code)
                    indices=[slots[(i*len(slots))//len(code)]for i in range(len(code))]
                    data,norm=transplant(full,read,indices)
                elif label=='fixctrl':data,norm=transplant(read,alt,code)
                elif label in ('fix0','fix1','fix2'):
                    who=int(label[-1])
                    rr=ro[r].index(who)
                    orders=[fixorder(x,j,rr,who)for j in range(6)]
                    tmp=render(m,x,orders,'w',direct)
                    assert tmp.n==d.n and torch.equal(tmp.pre[:,a:],d.pre[:,a:])
                    sr=e.encode(tmp);e.o=reader
                    data,norm=transplant(read,sr,code)
                    del sr,tmp
                elif label.startswith('induce'):
                    data=read
                    fop=edit(reader,source,sel,label,r,actlog[label])
                elif label in ('fixed0','fixed1','anchor0'):
                    use=isolated if label=='anchor0'else live
                    background=join(sub(read,slice(0,a)),sub(take(use,[int(label[-1])]*6),slice(a,None)))
                    data,norm=transplant(background,source,code)
                elif label in ('onlyperson','onlylink'):
                    assert not d.ext
                    a1=[list(qq) for qq in wo]
                    # Replace symbols or names alone. These are controls, not fact-preserving donors.
                    byname=label=='onlylink'
                    tt=[]
                    for order in wo:
                        xx=dict(x,**{('name_only'if byname else'link_only'):ro[r]})
                        tt.append(render(m,xx,[order],'w',direct).pre)
                    alt_pre=torch.cat(tt,0)
                    assert torch.equal(alt_pre[:,a:],reader.pre[:,a:])
                    tmp=NS(**vars(reader));tmp.pre=alt_pre
                    other=e.encode(tmp);e.o=reader
                    data,norm=transplant(read,other,code)
                    del other
                else:raise KeyError(label)
                if norm is not None:motion[label].extend(norm.tolist())
                ans=answer(e.ask(data,fop))
                del data
            observations.extend(branch(x,m.tag,label,r,w,v)for w,v in enumerate(ans))
        if record:actual.append(traces)
        del read,full
    if record:
        checks['geometry']=geometry(e,d,live,source,cap,actual,sel)
    for key,v in actlog.items():
        checks['patches'][key]=v
        assert len(v)==6
    if testlog:checks['self_edit']=testlog
    checks['norm']={lab:float(np.mean(v))for lab,v in motion.items()}
    checks['sec']=time.monotonic()-start
    assert len(observations)==36*len(arms) and len(set(arms))==len(arms)
    return dict(obs=observations,diag=checks)
