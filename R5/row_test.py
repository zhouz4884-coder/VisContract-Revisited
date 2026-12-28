"""CPU checks of exact ragged quantization, controls and rotation, keeping server code untouched."""
import torch,math,numpy as np
from pathlib import Path
from types import SimpleNamespace
from code_test import extract
from row_controls import unit
import ast
def run():
    torch.manual_seed(472);rng=np.random.default_rng(83217);unit()
    b={'torch':torch,'DT':torch.bfloat16}
    extract('../bank.py',['codec','pack_codes','unpack_codes','expand'],b)
    env={'torch':torch,'math':math,'np':np,'DT':torch.bfloat16}
    tree=ast.parse(Path('family6.py').read_text())
    env['bank']=SimpleNamespace(**b);env['_old_expand']=b['expand']
    extract('family6.py',['expand'],env)
    env['b']=env['bank'];env['b'].expand=env['expand']
    extract('row_trial.py',['gather','pack_layer'],env)
    for N,D in [(7,128),(33,96),(257,256),(640,128)]:
        nums=[N,N,N//3,math.ceil(N/16),math.ceil(N/8),N//3,N-1]
        x=torch.randn(1,2,N+8,D).bfloat16();y=torch.randn_like(x)
        z=np.stack([np.pad(np.sort(rng.permutation(N)[:m]),(0,N-m),mode='edge')for m in nums])
        ix=torch.tensor(z,dtype=torch.long)
        ids,meta,v=env['pack_layer'](x,y,ix,5,5+N,True,nums)
        formed=env['expand'](ids,meta,2,128,True).reshape(len(ix),2,N,D)
        for j,m in enumerate(nums):
            val=x[0,:,5:5+N].index_select(1,ix[j,:m])
            kc,kp,_=b['codec'](val,2,128,True)
            assert torch.equal(formed[j,:,:m],env['expand'](kc,kp,2,128,True))
        print('matched',N,D,len(ix))
if __name__=='__main__':run()