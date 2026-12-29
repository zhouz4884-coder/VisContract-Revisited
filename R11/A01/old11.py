"""Only previously observed R10 1.25-bit J. This is not a new R11 DEV trial."""
from exec10 import *
import archive,aa10_repair
@torch.no_grad()
def main(job):
    torch.backends.cuda.matmul.allow_tf32=False;d=Path(job);d.mkdir()
    m=make_model('B');archive.strip(m)
    j=0;r=safe('R10/FixB/i0000.json');old=rd(r);data=rd(safe('R10/SecondB/i0000.json'))
    assert old['src']==W['dev'][0]['src']==data['src']
    p=enrich(base(m,j));pack={};seen={}
    for v in ('LS','IP'):
        a=data['results']['1.25']['files']['J_'+v];name=a['sha']+'.bin'
        f=safe('R10/SecondB/files/0/'+name)
        pk,logical=read_pk(m,a,f.parent)
        location(p,pk,logical);pack[v.lower()]=pk;seen[v]=a['sha']
    trial=aa10_repair.run_page(p,{'J':pack},S=1,audit=False)['layouts']['J']
    checks={}
    for k,y in trial['answers'].items():
        orig=old['results']['1.25']['layouts']['J']['answers'][k]
        checks[k]=dict(same=all(orig[n]==y[n]for n in ('first','own','history')),kl=max(abs(a-b)for a,b in zip(orig['kl'],y['kl'])))
    write(d/'trace.json',dict(model=m.env,j=j,source=digest(r),files=seen,checks=checks,peak=torch.cuda.max_memory_allocated()))
    print(checks,flush=True)
    assert all(x['same']and x['kl']<1e-8 for x in checks.values())
    print('completed',job)
if __name__=='__main__':main(sys.argv[1])