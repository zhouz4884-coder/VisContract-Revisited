"""Give the question access to one P, but use a V cache computed with the swapped P.
Keys and values are separately transplanted at their native absolute positions.
"""
from symbol import plan,cell
from setup_model import *
def intervention(design,symbols,dest,label):
    records=[];stamp=time.monotonic()
    u=len(ids(intro))
    common=run(block(intro,1))
    for bx,sub in enumerate(design):
        packed=[cell(r,symbols)for r in sub]
        x=rows([intro+p for p,v,*_ in packed])
        y=rows([v for p,v,*_ in packed])
        n=x.shape[1]
        first=run(x[::2,u:],fan(common,2))
        h=fan(first,2)
        v=tail(run(y,h),n)
        swap=byrow(v,[2,3,0,1])
        assert torch.equal(y,y[[2,3,0,1]]) and gap(v,swap)>0
        def calc(ck,cv,hide=False):
            past=cat(h,[(ak,bv)for (ak,_),(_,bv) in zip(ck,cv)])
            z=run(question.repeat(4,1),fan(past),[(u,n)]if hide else [],score=True)
            a,b=output(z)
            return dict(score=a,valid=b)
        arms={}
        arms['base']=calc(v,v)
        arms['K']=calc(swap,v)
        arms['V']=calc(v,swap)
        arms['KV']=calc(swap,swap)
        arms['hideP']=calc(v,v,True)
        digit_mask=(y[:,:,None]==digits).any(-1)
        symbols_mask=(y[:,:,None]==torch.tensor([ids(' '+s)[-1]for s in symbols])).any(-1)
        assert torch.equal(digit_mask.sum(-1),torch.tensor([4]*4)) and torch.equal(symbols_mask.sum(-1),torch.tensor([4]*4))
        def partial(mark):
            return [(torch.where(mark[:,None,:,None],bk,ak),val)for (ak,val),(bk,_)in zip(v,swap)]
        if label!='extra':
            arms['digit']=calc(partial(digit_mask),v)
            arms['other']=calc(partial(~digit_mask),v)
            arms['id']=calc(partial(symbols_mask),v)
        if bx==0:
            # The same-source transplant must reproduce the full raw logits.
            ref=run(question.repeat(4,1),fan(cat(h,v)),score=True)
            sham=run(question.repeat(4,1),fan(cat(h,[(k.clone(),val.clone())for k,val in v])),score=True)
            assert torch.equal(ref,sham)
            # Identical V and identical question, changed P cannot be read once hidden.
            ref=run(question.repeat(4,1),fan(cat(h,v)),[(u,n)],score=True)
            sham=run(question.repeat(4,1),fan(cat(byrow(h,[2,3,0,1]),v)),[(u,n)],score=True)
            assert torch.equal(ref,sham)
        records.append(dict(arms=arms,truth=[c[2]for c in packed],targets=packed[0][3]))
        if (bx+1)%6==0:print(symbols,bx+1,round(time.monotonic()-stamp,1),flush=True)
    put(Path(dest)/(label+'_sites.json'),records)
if __name__=='__main__':
    a=plan();b=plan()
    for syms,design,label in [('KMRT',a,'KMRT'),('1234',a,'1234'),('KMRT',b,'extra')]:
        intervention(design,syms,sys.argv[1],label)
