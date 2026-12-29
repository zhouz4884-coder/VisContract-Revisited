from base10 import *
import subprocess
h=rd('historical10.json')['sha'];rec={}
for f in ['engine4','batch8','bits','quant','low_archive','archive','visual','position_plan','tight_plan','dialog_io','prior']:
    name=('R6/'if f=='prior'else 'R8/')+f+'.py'
    src=safe(name);sha=digest(src);assert sha==h.get(name,sha)
    dst=Path(f+'.py')
    if not dst.exists():dst.write_bytes(src.read_bytes())
    assert digest(dst)==sha;rec[name]=sha
for f in ['protocol.md','predictions.json','models','tf_new','timm_lib','catalog']:
    src=P.parent/'R6'/f;assert src.resolve(strict=True)==src
    dst=P/f
    if not dst.exists():dst.symlink_to(src)
    assert dst.resolve()==src
for f in ['core9','partition9','partition_more','factor9','constant9']:
    n='R9/'+f+'.py';rec[n]=digest(safe(n));assert h[n]==rec[n]
for t in 'BENM':
    for folder,k in [('Talk','talk'),('Bank','bank')]:
        assert digest(safe(f'R8/{folder}{t}/env.json'))==W['spec'][t]['receipts'][k]
for j in range(12):image(j,True);qmeta(j,True)
for j in range(48):image(j);qmeta(j)
write('host10.json',dict(sources=rec,exe=sys.executable,gpus=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)))
print('preflight',len(rec),len(W['dev']))