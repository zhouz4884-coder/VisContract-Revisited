"""Read P213 CPU tensors only. Diagnostics conditioned on a frozen query and complete K.
python -B compare.py
"""
from pathlib import Path
import sys,json,math,hashlib,csv
import torch
torch.set_num_threads(4)
D=Path(__file__).resolve().parent
P=D.parents[1]/'VisContract_P14_2'/'results'/'p213'
OLD=D.parents[1]/'旧课题再选题'/'机会验证'/'readout'/'sources.json'
info=json.loads(OLD.read_text(encoding='utf8'))

def read(path,case):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info[str(case)]['files'][path.name]
    return torch.load(path,map_location='cpu',weights_only=True)
def sq(x):return x.square().sum()
def sqrt_psd(m):
    e,q=torch.linalg.eigh((m+m.mT)*.5)
    assert e.min()>-1e-6*max(1,float(e.max()))
    return (q*e.clamp_min(0).sqrt().unsqueeze(-2))@q.mT
def check():
    # Equality of the spectral envelope and a direct maximizing witness.
    gen=torch.Generator().manual_seed(318)
    for n in (1,2,7,28):
        for d in (2,6,10):
            def draw(*s):return torch.randn(*s,dtype=torch.float64,generator=gen)
            B=draw(4,n);B-=B.mean(1,True);C=draw(4,d)
            Z=draw(n,d);Z-=Z.mean(0,True);G=Z.mT@Z
            H=sqrt_psd(B@B.mT)
            spectral=sqrt_psd(H@(C@G@C.mT)@H).trace()
            if n==1:
                assert spectral==0
                continue
            # An explicit basis for the subspace orthogonal to the all-ones vector.
            Q=torch.linalg.qr(torch.ones(n,1,dtype=Z.dtype),mode='complete')[0][:,1:]
            T=Q.mT@Z
            mat=Q.mT@B.mT@C@T.mT
            u,s,vt=torch.linalg.svd(mat)
            opt=Q@(u@vt)@T
            torch.testing.assert_close(opt.mT@opt,G,rtol=1e-9,atol=1e-9)
            assert abs((B.mT@C*opt).sum()-spectral)<1e-5*max(1,float(spectral))
            assert abs(s.sum()-spectral)<1e-5*max(1,float(spectral))

def probe(case,step,layer,path,w,old):
    d=read(path,case)
    q=d['q'].reshape(4,7,128).double()/math.sqrt(128)
    k,v,kt,vt=[d[key][0].double() for key in ('visual_k','visual_v','text_k','text_v')]
    n=k.shape[1];ids=d['support'][0].long();m=ids.shape[1]
    assert ids.shape==(4,n*11//32)
    mask=torch.zeros(4,n,dtype=torch.bool).scatter_(1,ids,True)
    assert (mask.sum(1)==m).all()
    s=q@k.mT;t=q@kt.mT
    fullp=torch.cat((s,t),dim=2).softmax(2)
    p,pt=fullp[:,:,:n],fullp[:,:,n:]
    t0=t.softmax(2)@vt
    y=p@v+pt@vt
    # Rank across query heads within each KV group. Fixed, same count as recorded support.
    top=torch.topk(p.mean(dim=1),k=m,dim=1).indices
    dyn=torch.zeros_like(mask).scatter_(1,top,True)
    def subset(mb):
        pp=p*mb[:,None]
        return (pp@v+pt@vt)/(pp.sum(-1,True)+pt.sum(-1,True))
    x=subset(mask);rs=subset(dyn)
    def center(vec):return (vec*(~mask).unsqueeze(-1)).sum(1,True)/(n-m)
    # Static complement representative, scores include log group cardinality.
    lg=q@center(k).mT+math.log(n-m)
    sb=s.masked_fill(~mask[:,None],-torch.inf)
    weighted=torch.cat([sb,t,lg],2).softmax(2)
    bg=weighted[:,:,:n]@v+weighted[:,:,n:n+kt.size(1)]@vt+weighted[:,:,-1:]@center(v)
    # Exact visual mass, supported conditional mean. Needs all K but no unretained V.
    ps=p*mask[:,None];visual=p.sum(-1,True)
    calibrated=pt@vt+visual*(ps@v/ps.sum(-1,True))
    zero_v=pt@vt
    global_mean=pt@vt+visual*v.mean(1,True)
    actions={'no':t0,'fixed':x,'bg':bg,'sparse':rs,'fixed_calibrated':calibrated,
             'zero_value':zero_v,'global_mean':global_mean}
    def out(h):return h.reshape(-1)@w.mT
    truth=out(y)
    pred={name:out(h) for name,h in actions.items()}
    losses={name:float(sq(f-truth)) for name,f in pred.items()}
    assert abs(losses['fixed']-old[path.name])<1e-6
    summary=dict(case=case,step=step,layer=layer,visual_mass=float(visual.mean()),
                 pre_norm_no=float(sq(y-t0)),pre_norm_fixed=float(sq(y-x)),
                 pre_norm_sparse=float(sq(y-rs)),pre_norm_bg=float(sq(y-bg)),
                 pre_norm_global_mean=float(sq(y-global_mean)),pre_norm_zero_value=float(sq(y-zero_v)),
                 pre_norm_fixed_calibrated=float(sq(y-calibrated)),
                 background_detail_cross=float(2*((out(global_mean)-pred['no'])@(truth-out(global_mean)))),
                 **losses)
    records=[]; moment_cache={}
    # The full K is assumed scanned. A training-free nested feature map uses
    # every 16th column, then all columns; spatial alternative uses 8 bins.
    kv_total=k.mT@v
    spatial=torch.arange(n).mul(8).div(n,rounding_mode='floor')
    tile_total=torch.zeros(4,8,128,dtype=v.dtype)
    tile_total.index_add_(1,spatial,v)
    for aa,bb in [('no','fixed'),('fixed','bg'),('fixed','fixed_calibrated'),('fixed','sparse'),('bg','sparse'),('no','sparse'),
                  ('no','zero_value'),('no','global_mean'),('zero_value','global_mean'),('global_mean','sparse')]:
        # The union is already available; the sparse ranking never uses unseen V.
        known=torch.zeros_like(mask)
        if {aa,bb} & {'fixed','bg','fixed_calibrated'}:known|=mask
        if bb=='sparse':known|=dyn
        z=pred[bb]-pred[aa]
        direction=(z@w).reshape(4,7,128)
        gap=losses[aa]-losses[bb]
        assert abs(2*z@(truth-pred[aa])-sq(z)-gap)<1e-7*max(1,abs(gap))
        center_full=pt@vt+(p*known[:,None])@v
        radius=0.; bound_frob=0.; head_radius=0.; nonzero=0
        extras={name:[0.,0.,0.] for name in ('tile8','key8','key128')}
        for g in range(4):
            ix=known[g];nmiss=int((~ix).sum());nonzero+=nmiss
            if not nmiss:continue
            # Builder's total moments; no unseen V is needed to subtract known rows.
            vt_all=v[g];vv=vt_all[ix]
            G=vt_all.mT@vt_all-vv.mT@vv
            u=(vt_all.sum(0)-vv.sum(0))/nmiss
            G-=nmiss*torch.outer(u,u)
            a=p[g][:,~ix]
            center_full[g]+=a.sum(1,True)*u
            b=a-a.mean(1,True)
            c=direction[g]
            h=b@b.mT
            hh=sqrt_psd(h)
            radius+=2*float(sqrt_psd(hh@(c@G@c.mT)@hh).trace())
            bound_frob+=2*math.sqrt(max(0.,float((h*(c@c.mT)).sum()*G.trace())))
            head_radius+=2*float((h.diag()*(c@G@c.mT).diag()).clamp_min(0).sqrt().sum())
            has_fixed=bool({aa,bb} & {'fixed','bg','fixed_calibrated'})
            mask_tag=(('union' if has_fixed else 'dyn') if bb=='sparse'
                      else ('fixed' if has_fixed else 'none'))
            for name,slot in extras.items():
                tag=(mask_tag,g,name)
                if tag not in moment_cache:
                    if name=='tile8':
                        f=torch.nn.functional.one_hot(spatial,num_classes=8).double()
                        cross=tile_total[g]-f[ix].mT@vv
                        f=f[~ix]
                    else:
                        stride=16 if name=='key8' else 1
                        f=k[g,:,::stride]
                        cross=kv_total[g,::stride]-f[ix].mT@vv
                        f=f[~ix]
                    cross=cross-torch.outer(f.sum(0),u)
                    f=f-f.mean(0,True)
                    inv=torch.linalg.pinv(f.mT@f,hermitian=True,rtol=1e-10)
                    pp=b@f
                    mu=pp@inv@cross
                    hg=h-pp@inv@pp.mT
                    gg=G-cross.mT@inv@cross
                    moment_cache[tag]=mu,(hg+hg.mT)/2,(gg+gg.mT)/2
                mu,hg,gg=moment_cache[tag]
                slot[0]+=2*float((c*mu).sum())
                root=sqrt_psd(hg)
                slot[1]+=2*float(sqrt_psd(root@(c@gg@c.mT)@root).trace())
                slot[2]+=2*float((hg.diag()*(c@gg@c.mT).diag()).clamp_min(0).sqrt().sum())
        mid=float(2*z@(out(center_full)-pred[aa])-sq(z))
        tol=1e-7*max(1,abs(gap))
        assert abs(mid-gap)<=radius+tol,(mid,gap,radius)
        assert radius<=bound_frob+tol
        assert radius<=head_radius+tol
        extra={}
        for name,(delta,r,hb) in extras.items():
            assert abs(mid+delta-gap)<=r+tol
            assert abs(delta)+r<=radius+tol
            assert r<=hb+tol
            extra[name+'_center']=mid+delta
            extra[name+'_radius']=r
            extra[name+'_sharp']=int(abs(mid+delta)>r+tol)
            extra[name+'_head']=int(abs(mid+delta)>hb+tol)
            extra[name+'_correct']=int((mid+delta)*gap>0)
        assert abs(extras['key128'][0]-extras['key8'][0])+extras['key128'][1]<=extras['key8'][1]+tol
        records.append(dict(case=case,step=step,layer=layer,source=aa,target=bb,
                            moved=float(sq(z)),gap=gap,estimated=mid,sharp_radius=radius,
                            loose_radius=bound_frob,head_radius=head_radius,certified=int(abs(mid)>radius+tol),
                            head_certified=int(abs(mid)>head_radius+tol),
                            combined_certified=int(abs(mid)>min(head_radius,bound_frob)+tol),
                            loose_certified=int(abs(mid)>bound_frob+tol),
                            correct_sign=int(mid*gap>0),unknown_GQA_rows=nonzero,**extra))
    return summary,records

def main():
    check()
    summary=[];pairs=[]
    for c in (80,83):
        folder=P/f'capture{c}_v2'/'readout'
        old={r['file']:r['post_wo_squared_error']['actual'] for r in json.loads((folder/'readout_analysis.json').read_text())['rows']}
        for wfile in sorted(folder.glob('wo_l*.pt')):
            layer=int(wfile.stem.split('_l')[1]);w=read(wfile,c).double()
            for step in (0,32):
                s,e=probe(c,step,layer,folder/f't2_s{step}_l{layer}.pt',w,old)
                summary.append(s);pairs.extend(e)
    assert len(summary)==28 and len(pairs)==280
    for fn,rows in [('loss.csv',summary),('pairs.csv',pairs)]:
        with (D/fn).open('w',newline='',encoding='utf8') as fd:
            out=csv.DictWriter(fd,fieldnames=rows[0].keys())
            out.writeheader();out.writerows(rows)
    print('CPU',torch.__version__,sys.version.split()[0],len(summary),len(pairs))
if __name__=='__main__':main()

