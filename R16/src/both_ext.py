"""Post-hoc paths use separate outputs and the same read-only model weights."""
import sys,torch,precision,factor
from loader_L import load
t=sys.argv[1];assert t=='L'
m=load(t)
precision.llama=lambda name:m
factor.third=lambda name:m
with torch.no_grad():
    factor.run_ex(t)
    precision.main(t)
