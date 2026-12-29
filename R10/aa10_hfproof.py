"""Synthetic H>1 mask-path test. Call with the already loaded model. No data or labels."""
import torch


@torch.inference_mode()
def check(m,*,orig=None,device=None,lengths=(1,31,33,65,128)):
    if orig is None:
        import engine4
        orig=engine4.ORIG
    if device is None:device=next(m.net.parameters()).device
    rule=m.rule;G=rule['sources']['global']
    points=sorted(set([G[0],G[-1],rule['full'][-1]]))
    rows=[]
    for layer in points:
        s=rule['owner'][layer];mod=m.lm.layers[layer].self_attn
        hh=rule['heads'];H=m.net.config.text_config.num_attention_heads
        dim=rule['price'][s]//(4*hh)
        assert H>1 and H%hh==0
        groups=torch.arange(H,device=device)//(H//hh)
        scale=(groups+1).double()
        types=[torch.float32,torch.bfloat16]
        for length in lengths:
            b=8;half=128
            assert length<=2*half
            q=torch.zeros(b,H,length,dim,device=device,dtype=torch.bfloat16)
            k=torch.zeros(b,hh,2*half,dim,device=device,dtype=q.dtype)
            v=torch.zeros_like(k)
            # Each KV head returns its own constant on the first half and zero on the second.
            v[:,:,:half,0]=(1+torch.arange(hh,device=device))[None,:,None]
            # All rows have a distinguishable slope, reversed on even rows.
            slope=(torch.arange(H,device=device)-(H-1)/2).float()*.75
            bias=torch.stack([slope*((-1)**i) for i in range(b)])
            zero=torch.zeros(b,1,length,2*half,device=device,dtype=q.dtype)
            kwargs=dict(scaling=1.,dropout=0.,is_causal=False,sliding_window=None)
            base=orig(mod,q,k,v,zero,**kwargs)[0]
            assert base.shape==(b,length,H,dim)
            for dtype in types:
                mask=zero.expand(b,H,length,2*half).to(dtype).contiguous()
                try:
                    dummy=orig(mod,q,k,v,mask,**kwargs)[0]
                except (RuntimeError,ValueError,TypeError,AssertionError)as exc:
                    if dtype is not torch.float32:raise
                    rows.append(dict(layer=layer,source=s,length=length,heads=H,kv_heads=hh,dim=dim,
                        dtype=str(dtype),error=type(exc).__name__,message=str(exc)[:280],passed=False))
                    continue
                # In the default path all heads see the same K and V within a GQA group.
                mask[...,:half]=bias[:,:,None,None].to(dtype)
                out=orig(mod,q,k,v,mask,**kwargs)[0]
                observed=out[...,0].double()
                target=(bias.to(dtype).double().sigmoid()*scale)[:,None,:]
                err=(observed-target).abs()
                collapse=(observed-target[:,:,:1]/scale[0]*scale).abs()
                repeated=(observed[:,0]-target[:,0]).abs()
                rows.append(dict(layer=layer,source=s,length=length,heads=H,kv_heads=hh,dim=dim,
                           dtype=str(dtype),headwise_max=float(err.amax()),first_head_only_max=float(collapse.amax()),
                           zero_mask_equal=torch.equal(base,dummy),native_zero_max=float((dummy-base).abs().amax()),
                           headwise_by_head=repeated.amax(0).tolist(),passed=bool((err<.01).all()and
                           (observed[0,0,1:]>observed[0,0,:-1]).all()and
                           (out[...,1:]==0).all()and (collapse.amax()>.1))))
    return dict(tag=m.tag,sdpa_test='zero Q/K, separate logits by head; synthetic, not endpoint evidence',
                cases=rows,pass_all=all(t['passed']for t in rows),
                pass_bf16=all(t['passed']for t in rows if t['dtype']=='torch.bfloat16'))

