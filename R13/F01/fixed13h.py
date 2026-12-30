"""Teacher reads. Source hash, endpoint and first-answer position checked before probes."""
from base13b import *
import geo13final as geo13
def view(d,turn,caps,steps=256,temp=None,check=True):
    rows=[];s,e=d.p.s,d.p.start
    for i,(q,k,v) in caps.items():
        owner=d.pl['owner'][i]
        K,V=d.p.full[owner]
        # Prefix plus a causal suffix. At final unpadded query every prefix key is visible in the original runtime.
        assert K.shape[2]==e and q.shape[2]==k.shape[2]==v.shape[2] and q.shape[0]==1
        if d.m.tag!='Q':assert e+q.shape[2]<d.m.rule['window']
        H=q.shape[1];h=K.shape[1];div=H//h;D=q.shape[-1]
        assert H==div*h and D==K.shape[-1]
        scale=D**-.5 if d.m.tag=='Q' else 1.
        scaled=q[0,:,-1,:]
        orig=(scaled.double()/scale).bfloat16()
        assert torch.equal(orig.float()*scale,scaled),('noninvertible teacher scale',d.m.tag,i)
        qi=orig.double().reshape(h,div,D)
        def logits(u):return ((qi@u[0].double().transpose(1,2))*scale).reshape(H,-1)
        a=torch.cat([K[:,:,:s],k],2);b=torch.cat([V[:,:,:s],v],2)
        tx=logits(a)
        t=(tx.softmax(-1).reshape(h,div,-1)@b[0].double()).reshape(H,D)
        def vals(vi):return vi[0,:,s:e].repeat_interleave(div,0)
        kl,vl=d.packs['12'][owner];kh,v1=d.packs['21'][owner]
        W=d.m.lm.layers[i].self_attn.o_proj.weight.detach()
        ui=geo13.site(i,turn,logits(K[:,:,s:e]),logits(kl[:,:,s:e]),logits(kh[:,:,s:e]),
          vals(V),vals(vl),d.mu[owner].repeat_interleave(div,0),t,tx.logsumexp(-1),W,
          v1=vals(v1),cal=d.cal,steps=steps,temperatures=temp,
          cpu_check=check and d.cal and d.j==0 and i in [0,d.m.rule['full'][0]])
        rows.append(ui)
    return rows
def page(d,denom=None,steps=256,temp=None,check=True):
    views=capture(d); sites=[]
    for it,(_,caps) in enumerate(views,1):
        sites+=view(d,it,caps,steps,temp,check)
    details=geo13.page(sites,denom,cal=d.cal)
    return details,[y[0].clone() for y,caps in views]
@torch.no_grad()
def run(tag,label,mode,denpath='-',count='0'):
    folder=Z/label/tag;cal=mode=='cal'
    assert mode in ['cal','dev','temperature']
    assert cal or denpath!='-'
    is_cal=mode!='dev'
    temp={} if mode=='temperature' else None
    denom=None if cal else read(Z/denpath/tag/'summary.json')['denom']
    m,meta=env(tag);write(folder/'env.json',meta)
    pages=[];total=12 if is_cal else 48
    for j in range(int(count) or total):
        t=r.clock();torch.cuda.reset_peak_memory_stats()
        d=open_page(m,j,is_cal)
        details,first=page(d,denom,temp=temp)
        pages.append(details)
        out=dict(detail=details,receipt=d.receipt,sha=[older.hash_tensor(y) for y in first],moments=d.stats)
        secs=r.clock()-t
        out.update(time=secs,peak=torch.cuda.max_memory_allocated())
        write(folder/f'p{j:02d}.json',out)
        print('teacher',tag,j,len(details['sites']),round(secs,3),out['peak']>>20,flush=True)
        del d,first
        if j==3:print('initial 4 complete',flush=True)
    if int(count) and int(count)<total:return
    if is_cal:
        summary=geo13.calibration(pages)
        if summary['Q']['decision']=='refine':
            pg=[]
            for j in range(12):
                d=open_page(m,j,True)
                o,_=page(d,steps=4096,check=False)
                pg.append(o);write(folder/f'refine{j:02d}.json',o)
                print('refined',tag,j,flush=True)
            summary=geo13.calibration(pg)
        if temp is not None:summary['temperature_fit']=geo13.fit_temperatures(temp,summary)
        print(tag,summary['Q'],summary['eta'])
    else:
        summary=geo13.summary(pages)
    write(folder/'summary.json',summary)
if __name__=='__main__':run(*sys.argv[1:])
