"""Profile a single, separate development write operation. One process-local model."""
import time,faulthandler,sys,torch
import transfer
torch.cuda.set_per_process_memory_fraction(.53,0)
t=time.time()
def mark(obj,name):
    f=getattr(obj,name)
    def wrap(*a,**kw):
        torch.cuda.synchronize()
        print('begin',name,round(time.time()-t,2),flush=True)
        r=f(*a,**kw)
        torch.cuda.synchronize()
        print('end',name,round(time.time()-t,2),flush=True)
        return r
    setattr(obj,name,wrap)
for name in ('setup','save'):mark(transfer,name)
for name in ('block','feats'):mark(transfer.a,name)
faulthandler.dump_traceback_later(8,repeat=True)
transfer.main()
