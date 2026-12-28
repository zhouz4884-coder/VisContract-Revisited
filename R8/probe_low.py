"""One no-label calibration input to test the backward path. Not included in candidate selection."""
import torch
torch.cuda.set_per_process_memory_fraction(.49)
import fisher8
from engine4 import Model,iterate
m=Model('B');r=next(iterate('dev',0,1));d=fisher8.train(m,0,r)
print('preflight',d['T'],d['zero_sum'],max(d['base_diff']),torch.cuda.max_memory_allocated()//2**20)
print('completed',1)