"""Qwen3-VL patch projection only. A full-size, unpadded stride-sized Conv3d is affine per patch.
Test numerical differences against the loaded module; never use a surrogate as a native measurement."""
from pathlib import Path
import sys,json,time,torch
import torch.nn.functional as F
import transfer as tr
original=tr.setup
if sys.argv[1].startswith('probe'):torch.cuda.set_per_process_memory_fraction(.53,0)
def init():
    net=original();conv=net.model.visual.patch_embed.proj
    assert conv.stride==conv.kernel_size and conv.padding==(0,0,0) and conv.dilation==(1,1,1) and conv.groups==1
    ref=conv.forward;tested=[]
    def call(x):
        assert tuple(x.shape[-3:])==tuple(conv.kernel_size)
        w=conv.weight.flatten(1)
        bias=conv.bias
        r=torch.stack([torch.addmv(bias,w,u) for u in x.flatten(1).unbind(0)]).reshape(x.size(0),-1,1,1,1)
        if not tested or len(tested)<2:
            y=x[:64].contiguous()
            m=ref(y)
            assert torch.equal(m,ref(y))
            diff=(m.float()-r[:64].float())
            v=dict(source=tr.sha(__file__),n=64,exact=bool(torch.equal(m,r[:64])),eq=float((diff==0).float().mean()),max_abs=float(diff.abs().max()),rel=float(diff.norm()/m.float().norm()))
            tested.append(v)
            print('projection check',v,flush=True)
            tr.write(Path(sys.argv[1])/'projection.json',tested)
            assert v['exact']
        return r
    conv.forward=call
    return net
tr.setup=init
if __name__=='__main__':tr.main()
