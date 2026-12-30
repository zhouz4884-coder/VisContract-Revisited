"""Per-process adapter; original modules and old files are read-only. Actual pages are bound only via guard12."""
from guard12 import *
import math,struct,torch,random,numpy as np,inspect,platform
from types import SimpleNamespace
from pack12 import Pack,encode,contraction,GRID,catalog
import codec10 as c,exec10 as x,cal11,archive
import read11,engine4
def setup(tag):
 assert torch.cuda.device_count()==1 and Path.cwd()==A
 torch.set_num_threads(1);torch.manual_seed(6123012);random.seed(6123012);np.random.seed(6123012)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert torch.cuda.get_device_name().endswith('RTX 3090')
 import transformers as tr
 meta=rd(D/'audit/preflight.json')
 assert meta['allow']==W_HASH
 for p,d in meta['source'].items():fileok(A/p,d)
 for p,h in rd(A/'inputs11.json')['deps'].items():fileok(A/'deps'/p,h)
 m=x.make_model(tag)
 if tag!='Q':archive.strip(m)
 q=rd(fileok(A/old(tag)/'env.json',FROZEN[old(tag)+'/env.json']))
 previous=q['env']
 for k,v in previous.items():
    if k not in ('uuid','device'):assert m.env[k]==v,('changed engine',k)
 assert key(m.rule)==key(previous['prior'])
 assert q['native_hash']==H(inspect.getsource(type(m.lm.layers[0].self_attn).forward).encode())
 assert m.rule['owner']==plan0(tag+'_rot')['owner']and m.rule['price']==plan0(tag+'_rot')['price']
 return m,dict(tag=tag,prior_env=key(previous),transformers=tr.__version__,torch=str(torch.__version__),model=m.env,code=key(inspect.getsource(x.make_model)),seed=6123012,
           cuda=torch.version.cuda,device=str(torch.cuda.get_device_properties(0).uuid),tf32=torch.backends.cuda.matmul.allow_tf32,det=torch.are_deterministic_algorithms_enabled(),cudnn_det=torch.backends.cudnn.deterministic,bench=torch.backends.cudnn.benchmark,
           version=platform.python_version(),native_hash=q['native_hash'],at=utc())
def kld(ref,z):
    a=ref.float().log_softmax(-1).double();b=z.float().log_softmax(-1).double()
    ans=(a.exp()*(a-b)).sum(-1)
    if not torch.isfinite(ans).all()or ans.min()<-1.e-5:raise FloatingPointError('invalid KL')
    return ans
def clock():torch.cuda.synchronize();return time.monotonic()
def check_protocol():
 a=rd(D/'protocol.lock.json')
 for f,h in a['sha'].items():fileok(D/f,h)
 fileok(A/'protocol.r2.lock.json',V_HASH);fileok(R/'protocol.lock.json',R_HASH)
 return hfile(D/'protocol.lock.json')
def calibration_page(m,j):
 t=m.tag;ref=calmeta(t,j)
 p,seq,T,z,cap=cal11.get(m,j)
 assert ref['history']==key(seq)and ref['src']==p.src and T==ref['T']
 z1,caps=x.watch(p,seq,T)
 assert torch.equal(z1,z) and set(caps)==set(cap)
 assert all(torch.equal(a,b)for i in caps for a,b in zip(caps[i],cap[i]))
 return p,seq,T,z
def readfile(path,entry):
 b=direct(path).read_bytes();assert H(b)==entry['sha']and len(b)==entry['bytes']
 return b
