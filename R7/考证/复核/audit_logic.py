"""CPU-only tests using synthetic weights. Imports local review targets only. Run with -B."""
from pathlib import Path
import math, os, sys
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"LCKV"))
import torch
import lckv_ref as ref
import natural as natural
import probe as probe
from dataclasses import replace

def test():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    d=ref.Shape(vocab=59,width=24,ff=48,heads=4,kv_heads=2,dim=6)
    weights={k:torch.randn(*shape)*.06 if len(shape)>1 else torch.ones(shape) for k,shape in d.shapes().items()}
    model=ref.W10(weights,d)
    # t=128: 127 possible real keys for upward; dummy adds one to denominator.
    q=torch.zeros((1,4,1,6))
    v=torch.ones((1,2,128,6))
    v[:,:,127]=1000
    sample=ref.Page(torch.zeros_like(v),v,torch.arange(128),torch.zeros(128))
    up=model._attention(q,sample,torch.tensor([128]),True)
    same=model._attention(q,sample,torch.tensor([128]),False)
    assert torch.allclose(up,torch.full_like(up,127/128))
    assert torch.allclose(same,torch.full_like(same,(127+1000)/128))
    # Published prefill plan leakage test under changed subsequent tokens.
    tokens=torch.randint(1,d.vocab,(2,145))
    for cut in (1,9,64,127):
        pair=tokens[:,:128].clone()
        pair[1,:cut]=pair[0,:cut]
        y,cache=model.prefill(pair,method="native")
        identical=pair.clone()
        identical[1]=identical[0]
        baseline,original=model.prefill(identical,method="native")
        assert torch.equal(y[:,:cut],baseline[:,:cut])
        print('cut',cut,'same-slot prefix exact; equal-input between-slot absmax',float((baseline[0,:cut]-baseline[1,:cut]).abs().max()))
        for idx,page in cache.pages.items():
            for field in ('k','v'):
                assert torch.equal(getattr(page,field)[:,:,:cut],getattr(original.pages[idx],field)[:,:,:cut])
    # Identical post-prefix behavior through t=134 when only the unobserved future differs.
    tokens[1,:135]=tokens[0,:135]
    _,pre=model.prefill(tokens[:,:128],method="native",last_only=True)
    for mode in ["released","paper"]:
        query=tokens[:,128:144]
        x=replace(pre,mode=mode)
        policy="sequential" if mode=="released" else "paper"
        for modelclass,plans in [(natural.Batch,natural.schedule()),(probe.Study,probe.plans())]:
            n=len(plans)
            driver=(modelclass(model,[13,13],128,16,plans,False,0) if modelclass is natural.Batch else
                    modelclass(model,[13,13],plans))
            y,_=driver.prefill(query.repeat_interleave(n,0), natural.expand(x,n),method=policy)
            y=y.view(2,n,16,d.vocab)
            identical=query.clone()
            identical[1]=identical[0]
            baseline,_=driver.prefill(identical.repeat_interleave(n,0),natural.expand(x,n),method=policy)
            baseline=baseline.view(2,n,16,d.vocab)
            assert torch.equal(y[:,:,:7],baseline[:,:,:7])
            assert (y[1,:,7:]!=baseline[1,:,7:]).any()
            if modelclass is probe.Study:
                for row in range(22):
                    for index,(tag,(who,label)) in enumerate(plans.items()):
                        mask=driver.a[row,index]
                        if row not in who:
                            assert torch.all(mask==0)
                            continue
                        assert torch.isfinite(mask[:128]).sum()==10 and torch.all(mask[128:]==0)
                        assert mask[0]==0 and mask[127]==0
                        if label=='weight':
                            assert int((mask>0).sum())==8
                ans=natural.stats(y,tokens[:,129:])
                for j in range(2):
                    for k in range(n):
                        literal=-torch.log_softmax(y[j,k].double(),-1)[torch.arange(16),tokens[j,129:]].mean()
                        assert abs(ans[j][k][0]-literal)<2.e-6
    for ix in range(96):
        region,chosen=natural.support(ix)
        assert len(set(chosen))==8 and set(chosen)<=set(region)==set(range(1,127))
    # Finite-mask counterexample. Real native FA2 and this reference skip this row.
    fl=torch.finfo(torch.float32).min
    causal=torch.tensor([0.,fl,fl])
    diag=torch.tensor([fl,0.,0.])
    first=(causal+diag).softmax(-1)
    print('finite-min fully masked toy row',first.tolist())
    assert torch.allclose(first,torch.full_like(first,1/3))
    print('PASS 4 cuts, 2 modes x (25+44) actions, shifted read, 96 selections, FP64 token score')
if __name__=="__main__":
    with torch.inference_mode():test()

