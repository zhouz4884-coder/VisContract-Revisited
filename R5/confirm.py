"""Fixed configuration on additional parents after the budget/layout decisions."""
from pathlib import Path
import numpy as np,json,sys,time,os,torch,zipfile,io,hashlib,math
import row_trial as rt,row_controls as rc,row_solver,focus_file as ff,adapters3 as ad
from adapters3 import sha,write,a,t,DT
def policies(meta):
    opts=meta['layout'];base=opts['rows']
    c=np.array(opts['c']);H,D,N=opts['H'],opts['D'],opts['N']
    assert (N,H,D)==(256,4,256)
    lin=row_solver.solve((c*c).tolist(),N,H,D,29)
    sq=row_solver.solve(c.tolist(),N,H,D,29)
    assert sq==base['sqrt']
    arm={'bf':base['all'],**base,'linear':lin}
    for tag in ('_uniform','_ring'):
        for k in ['flat','sqrt','linear','global5']:arm[k+tag]=arm[k]
    for k in ('calibrated','last','left'):
        arm[k+'_ring']=base[k]
    arm['duplicate']=sq
    cost={k:sum(rc.cost(v,H,D)for v in val)for k,val in arm.items()}
    assert all(v<=cost['global5']for k,v in cost.items()if k not in ('all','bf'))
    return arm,cost
def create(net,proc,im,src,arms,org,check):
    cache,s,e,pos,tpl,cut=ff.prefix(net,proc,im);N=e-s
    z,ok,_=a.feats(cache,s,e,torch.float32)
    def last(tab):return max(n for v in tab.values()for n in v if n<N)
    stops=sorted(set([16,org['flat'],min(last(org['rows']),int(ok.sum())),min(last(arms),int(ok.sum()))]))
    rank=a.block(z,ok,stops)
    seen=torch.ones(N,dtype=torch.bool,device='cuda');seen[rank]=False
    rank=torch.cat([rank,torch.arange(N,device='cuda')[seen]]).cpu().numpy()
    assert len(np.unique(rank))==N
    ring=np.random.default_rng(int(src[:16],16)).permutation(N)
    cursors={k:0 for k in arms if k.endswith('_ring')}
    order=list(arms);data=[];counter={k:np.zeros(N)for k in cursors}
    for j,(K,V)in enumerate(cache):
        independent=np.random.default_rng(int(hashlib.sha256((src+'layer'+str(j)).encode()).hexdigest()[:16],16)).permutation(N)
        ii=[];nums=[]
        for name,rows in arms.items():
            m=rows[j];nums.append(m)
            if name in cursors:
                u=ring[(np.arange(m)+cursors[name])%N]
                cursors[name]=(cursors[name]+m)%N;counter[name][u]+=1
            elif name.endswith('_uniform'):u=independent[:m]
            else:u=rank[:m]
            ii.append(np.pad(np.sort(u),(0,N-m),mode='edge'))
        idx=torch.tensor(np.stack(ii),device='cuda',dtype=torch.long)
        z=rt.pack_layer(K,V,idx,s,e,check,nums)
        data.append((*z,idx,torch.tensor(nums,device='cuda')))
    assert all(np.ptp(v)<=1 for v in counter.values())
    return (cache,s,e,pos),data,tpl,cut,order
@torch.inference_mode()
def main():
    job=sys.argv[1];d=Path(job);d.mkdir(exist_ok=False)
    if 'PHASE_MEM'in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    net,proc=ad.load('gemma')
    manifest=Path('WMini/env.json');meta=json.loads(manifest.read_bytes())
    settings,cost=policies(meta);orig=meta['layout']
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),source=sha(manifest),solver=sha(row_solver.__file__),row=sha(rt.__file__),settings=settings,cost=cost,inputs=sha("doc_ring96.zip"),questions=sha("doc_ring96.json")))
    st=time.time();j=0
    ff.SOURCES['ring']=('doc_ring96.zip','doc_ring96.json','doc')
    for tok in ['ring:0:96']:
        tag,lo,hi=tok.split(':');archive,qs,style=ff.SOURCES[tag]
        with zipfile.ZipFile(archive)as z:
            idx=json.loads(z.read('index.json'));questions=t.questions(qs)
            for i in range(int(lo),int(hi)):
                row=questions[i];raw=z.read(row['id']+'.jpg')
                src=hashlib.sha256(raw).hexdigest()
                assert src==idx[i]['sha']and src not in orig['calibration']and row['id']==idx[i]['id']
                im=ff.Image.open(io.BytesIO(raw)).convert('RGB')
                page,pack,tpl,cut,arms=create(net,proc,im,src,settings,orig,i==0)
                results=[]
                for u in row['qs']:
                    tok,s,e,c=ff.prep(net,proc,im,u['q'],style)
                    assert cut==c and torch.equal(tok['input_ids'][:,:cut],tpl['input_ids'][:,:cut])
                    ids=tok['input_ids'][:,cut:].cuda()
                    ans=rt.generate(net,proc,page,pack,arms,ids)
                    if i==0:assert ans==rt.generate(net,proc,page,pack,arms,ids)
                    results.append(dict(qid=u['id'],output=ans))
                del page,pack
                write(d/f'i{j:04d}.json',dict(src=src,set=tag,index=i,rows=results))
                j+=1;print(j,tag,i,round(time.time()-st,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert j==96
    print('completed',j)
if __name__=='__main__':main()