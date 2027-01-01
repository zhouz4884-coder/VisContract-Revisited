"""Ordinary full prompts, single-row mass-preserving interventions at all heads of layer 16.
Use the same 24 evaluation prefixes as patch.py. Other layer scans are exploratory only."""
from patch import cases
from setup_model import *
orig=q2.eager_attention_forward
assert len(question)==4
d=16
def check(qc,cache,code,layer,mode,finish=False):
    audit={}
    def edit(mod,q,k,v,mask,**kw):
        out,w=orig(mod,q,k,v,mask,**kw)
        if mod.layer_idx!=layer:return out,w
        num=q.shape[0]//4
        h=q.shape[1]
        expand=lambda t:t.repeat_interleave(h//t.shape[1],1)
        K=expand(k)[:,:,code];V=expand(v)[:,:,code]
        assert torch.equal(K,K[::4].repeat_interleave(4,0)) and torch.equal(V,V[::4].repeat_interleave(4,0))
        L=((q.double()@K.double().transpose(-1,-2))*mod.scaling).squeeze(2).unflatten(0,(num,4))
        col=L.mean(1,keepdim=True)
        col=col-col.mean(-1,keepdim=True)
        if mode.startswith('roll'):alt=L-col.roll(int(mode[-1]),-1)
        elif mode=='mean_only':alt=L.mean(1,keepdim=True).expand_as(L)
        else:alt=L-{'base':0,'center':1,'half':.5,'amplify':-1}[mode]*col
        if mode!='mean_only':
            delta=alt-L
            audit['interaction_change']=float((delta-delta.mean(1,keepdim=True)).abs().max())
            assert audit['interaction_change']<1.e-9
        W=w[:,:,0,code].double()
        mass=W.sum(-1,keepdim=True)
        M=alt.flatten(0,1).softmax(-1)*mass if mode!='base' else W
        audit['mass_change']=float((M.sum(-1,keepdim=True)-mass).abs().max())
        assert audit['mass_change']<1.e-12
        step=((M-W).unsqueeze(-2)@V.double()).squeeze(-2).float()
        audit['projected_mean']=float(mod.o_proj(step.flatten(1)).norm(dim=-1).mean())
        return out+step[:,None],w
    q2.eager_attention_forward=edit
    try:
        final=model.model(input_ids=qc,past_key_values=DynamicCache(cache),use_cache=True)
        z=model.lm_head(final.last_hidden_state[:,-1])
    finally:q2.eager_attention_forward=orig
    score,valid=output(z)
    result=dict(score=score,valid=valid,audit=audit,token=z.argmax(1).tolist())
    if finish:
        nxt=z.argmax(1)
        ids_out=[nxt]
        state=final.past_key_values
        for _ in range(3):
            if all(any(int(t) in (151643,151645) for t in ans)for ans in zip(*ids_out)):break
            res=model.model(input_ids=nxt[:,None],past_key_values=state,use_cache=True)
            nxt=model.lm_head(res.last_hidden_state[:,-1]).argmax(1)
            ids_out.append(nxt);state=res.past_key_values
        def decode(lst):
            end=next((j for j,t in enumerate(lst)if t in (151643,151645)),None)
            return tok.decode(lst[:end]).strip(),end is not None
        result['free']=[decode(x)for x in torch.stack(ids_out,1).tolist()]
    return z,result
def run_all(out):
    stamp=time.monotonic()
    results=[]
    for j in range(1,4):
        cs=cases[8*j:8*(j+1)]
        data=[table(''.join('ABCD'[p.index(i)] for i in range(4)),v,'1234','1234')for p,v in cs]
        x=rows([intro+s+t for s,t in data])
        code=torch.where((rows([t for s,t in data])[0,:,None]==digits).any(-1))[0]+60
        assert torch.equal(x[:,code],digits[torch.tensor([v for _,v in cs])])
        cache=fan(run(x,native=True))
        qs=question.repeat(8,1)
        before=run(qs[:,:-1],cache,native=True)
        full=run(qs,cache,score=True,native=True)
        baseline=run(qs[:,-1:],before,score=True,native=True)
        assert torch.equal(baseline.argmax(-1),full.argmax(-1))
        gap0=float((full-baseline).abs().max())
        records={}
        for mode in ['base','center','half','amplify','mean_only','roll1','roll2','roll3']:
            z,r=check(qs[:,-1:],before,code,d,mode,mode in ('base','center'))
            if mode=='base':assert torch.equal(z,baseline)
            records[mode]=r
        for layer in range(24):
            if layer!=d:
                z,r=check(qs[:,-1:],before,code,layer,'center')
                records[str(layer)]=r
        results.append(dict(runs=records,y=[[v[i]for i in p]for p,v in cs],gap=gap0))
        print(j,round(time.monotonic()-stamp,1),flush=True)
    put(Path(out)/'natural.json',results)
if __name__=='__main__':run_all(sys.argv[1])
