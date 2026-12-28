"""CPU-only unit tests for the archived format, padding mask and logical positions.
No network, no executable model files, no original tensor data. Python 3.11+, numpy, torch.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as NS
import ast
import io
import math
import hashlib
import struct
import numpy as np
import torch
import check_talk as a
sys.path.insert(0,str(a.P))
import quant, bits

DT=torch.bfloat16


class CPUBase:
    def __init__(self,p,arms):
        self.p=p
        self.arms=arms


def export_symbols(name, symbols, scope):
    # Extract only selected local definitions. No import of training/remote model code.
    raw=(a.P/name).read_text("utf8")
    code=raw.replace('device=\'cuda\'','device=\'cpu\'').replace('.cuda()', '.cpu()')
    root=ast.parse(code)
    keep=[node for node in root.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in symbols]
    assert len(keep)==len(symbols)
    exec(compile(ast.Module(body=keep,type_ignores=[]),name,"exec"),scope)


class FakeNet:
    def __init__(self,mdl,probe):
        self.config=NS(text_config=None)
        self.mdl=mdl
        self.probe=probe
        self.calls=0

    def __call__(self,input_ids,position_ids,past_key_values,**kw):
        size,t=input_ids.shape
        controller=self.probe.functions["sdpa"]
        start=controller.start
        lengths=self.mdl.lengths
        pad=[max(lengths)-n for n in lengths]
        for i in range(size):
            # All non-padding text positions begin at the true uncompressed prefix length.
            if t>1:
                assert position_ids[i,pad[i]:].tolist()==list(range(start,start+lengths[i]))
            else:
                assert position_ids[i,0]==start+lengths[i]+self.calls-1
        for i,owner in enumerate(self.mdl.rule["owner"]):
            mod=self.mdl.modules[i]
            H=self.mdl.rule["heads"]
            # Use a single channel for the routing check; real key/value widths are tested separately.
            q=torch.zeros(size,1,t,1,dtype=DT)
            text=torch.zeros(size,H,controller.history+t,1,dtype=DT)
            controller(mod,q,text,text)
        self.calls+=1
        return NS(logits=torch.zeros(size,1,5),past_key_values=past_key_values)


def simulate(tag):
    bank=a.result("Bank"+tag)
    spec=bank["env"]["prior"]
    L,unique,h,dims,prices,owner,g=a.architecture(tag,spec)
    saved=bank["items"][0]
    n=saved["N"]
    s=saved["s"]
    modules=[object()for _ in owner]
    mdl=NS(rule=spec,L=L,layers={id(x):i for i,x in enumerate(modules)},modules=modules)
    original=[tuple(torch.randn(1,h,s+n,d).bfloat16()for _ in range(2))for d in dims]
    p=NS(model=mdl,idx=torch.arange(s,s+n),n=n,end=s+n,start=s+n,position_rank=2,
         blocks=[original[i]for i in owner])
    probe=NS(DT=DT,functions={},SDPA=None,tr=NS(DynamicCache=lambda **_:None))
    scope=dict(torch=torch,np=np,DT=DT,math=math,quant=quant,bits=bits,hashlib=hashlib,
               struct=struct,e=probe,Read=CPUBase,SimpleNamespace=NS)
    export_symbols("batch8.py",{"Replay"},scope)
    scope["bt"]=NS(Replay=scope["Replay"])
    export_symbols("archive.py",{"encode","parse","replay"},scope)
    states={}
    memo={}
    for name,layout in saved["config"].items():
        blob,charged=scope["encode"](p,saved["order"],layout,memo)
        assert len(blob)==saved["storage"][name]["bytes"] and charged==saved["storage"][name]["charge"]
        start,decoded=scope["parse"](mdl,blob)
        assert start==s+n and len(decoded)==unique
        for i,(width,kb,vb)in enumerate(layout):
            for side,b in enumerate((kb,vb)):
                q=decoded[i][side]
                x=original[i][side]
                assert torch.equal(q[:,:,:s],x[:,:,:s]) and torch.isfinite(q).all()
                if b==16:
                    expected=x[:,:,s:].index_select(2,torch.tensor(sorted(saved["order"][:width])))
                else:
                    encoded=quant.prepare(x[:,:,s:],i,side)
                    expected=quant.encode(encoded,i,side,b)
                assert torch.equal(expected,q[:,:,s:])
        # Projection to one channel below only saves CPU for checking mask shapes and owner routing.
        states[name]=(start,[(x[...,:1].contiguous(),y[...,:1].contiguous()) for x,y in decoded])
    tests=0
    for labels,lengths in [
        (["full","cal","qcredit","qu33"],[80,83,73,71]),
        (["full","cal","qcredit","qu33"]*2,[80,83,73,71]+[80]*4),
        (["cal"],[80])]:
        mdl.lengths=lengths
        ctrl=scope["replay"](mdl,[states[k]for k in labels])
        width=max(lengths)
        def attention(mod,q,k,v,mask,**kw):
            nonlocal tests
            i=mdl.layers[id(mod)]
            root=owner[i]
            assert not kw["is_causal"] and q.size(2) in (1,width)
            pre=k.size(2)-ctrl.history-q.size(2)
            for j,(label,actual)in enumerate(zip(labels,lengths)):
                a0,b0=states[label][1][root]
                original_width=a0.size(2)
                assert torch.equal(k[j:j+1,:,:original_width],a0)
                assert torch.equal(v[j:j+1,:,:original_width],b0)
                # Independently derive allowed text keys by sequence offsets.
                end=ctrl.history+q.size(2)
                left=width-actual
                cols=torch.arange(end)
                allow=(cols>=left)&(cols[None,:]<=torch.arange(ctrl.history,end)[:,None])
                expected=torch.cat(((torch.arange(pre)<original_width).expand(q.size(2),-1),allow),dim=1)
                assert torch.equal(mask[j,0]==0,expected)
                assert torch.isneginf(mask[j,0][~expected]).all()
                tests+=1
            return q,None
        scope["ORIG"]=attention
        mdl.net=FakeNet(mdl,probe)
        def generate():
            _,cache=ctrl.forward(ctrl.p.suffix)
            for shift in range(2):
                _,cache=ctrl.forward(torch.ones(len(labels),1,dtype=torch.long),cache,width+shift)
            return None
        ctrl.generate=generate
        ctrl.answer_rows([[7]*n for n in lengths])
    return dict(files=len(states),mask_checks=tests)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    a.manifest()
    for name in (sys.argv[1:] or ("E","M")):
        print(name,simulate(name))

