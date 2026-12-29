"""Read-only, image-only prefix archiving on the frozen DEV order. Never reaches a question before all per-image packets are written."""
from cal11 import *
from fit11 import config,utc
from codec10 import header,blocks,store_one,parse_side
import geom11,read11,inspect
ORDER=[0,1,24,25]+[j for j in range(48)if j not in (0,1,24,25)]
def enter():
    check();local=rd('predictions.local.lock.json');full=rd('predictions.full.lock.json')
    assert full['local']==digest('predictions.local.lock.json')and local['layouts']==full['layouts']==digest('layouts.lock.json')
    assert local['protocol']==full['protocol']==digest('protocol.r2.lock.json')
    assert len(full['cells'])==len(local['cells'])==8 and set(full['cells'])==set(local['cells'])
    assert local['locked']<full['locked']
    return local,full
def make_env(m):
    att=m.lm.layers[0].self_attn
    src=inspect.getsource(type(att).forward)
    cfg=m.net.config.text_config
    cfg_map=cfg.to_dict()
    shape={n:cfg_map.get(n)for n in ('rope_scaling','rope_parameters','num_attention_heads','num_key_value_heads','head_dim','sliding_window','use_sliding_window','attn_logit_softcapping','max_position_embeddings','layer_types')}
    shape['actual_layers']=[{k:vars(l.self_attn).get(k) for k in ['head_dim','num_heads','num_key_value_heads','scaling','sliding_window']}for l in m.lm.layers]
    return dict(**jobenv(m),proof=digest('predictions.full.lock.json'),local=digest('predictions.local.lock.json'),layouts=digest('layouts.lock.json'),
             native_hash=H(src.encode()),attention_impl=src,config=shape,qk_norm=[[hasattr(l.self_attn,'q_norm'),hasattr(l.self_attn,'k_norm')]for l in m.lm.layers])
def variants(pl,n,g):
    if g=='IP1':return 'R',[i for i in pl['glob']if pl['layouts'][n][i][0]==1]
    return read11.mode_for(g),[]
def red(path,rec,m,mode,memo=None):
    # Only K1 receives CONST1. Decode all other sides from the unmodified file.
    assert path.resolve(strict=True)==path.absolute() and path.is_file()
    raw=path.read_bytes();assert H(raw)==rec['sha']and len(raw)==rec['bytes']
    power='CONST12'if mode=='CONST12'else 'LS'
    pk,plan,pos=blocks(raw,m.rule,power,'cuda',memo)
    assert plan==rec['layout']
    if mode=='CONST1':
        magic,off,s,N,logical,dims=header(raw,m.rule);assert magic==80512
        for i,(hh,d,_,bk,bv) in enumerate(dims):
            for side,b in enumerate((bk,bv)):
                off+=s*hh*d*2;size=c.charge(N,d,hh,side,b,'rot')
                if i in m.rule['sources']['global'] and b==1 and side==0:
                    k1=parse_side(raw[off:off+size],'cuda',hh,N,d,b,i,side,'rot',True)
                    K,V=pk[1][i];pk[1][i]=torch.cat((K[:,:,:s],k1),2),V
                off+=size
        assert off==len(raw)
    return pk,pos
def location(root,j,cell,digest_value):return root/'store'/str(j)/cell/(digest_value+'.bin')
def package(p,pl,root,j):
    cell=pl['unit'];shelf=c.Shelf(p,pl['codec']);directory=root/'store'/str(j)/cell
    refs={};controls={};checks=[];dedup={};price=p.model.rule['price'];tg=p.model.tag
    for name,plan in list(pl['layouts'].items())+[('BF',[[16,16]]*len(p.full))]:
        assert name=='BF'or (key(plan)==pl['cert'][name]['sha']and c.units(shelf.width,plan)==pl['cert'][name]['cap'])
        rr={}
        for mode in (pl['reads'][name]if name!='BF'else ['0']):
            entry,R=variants(pl,name,mode)
            h=c.file_key(plan,entry,shelf.G,R)
            if h not in dedup:
                pk,meta=store_one(shelf,directory,plan,entry,R)
                assert pk[0]==p.start and meta['bytes']==meta['header']+sum(meta['by_source'])
                dedup[h]=meta
                if mode in ('IP','IP1'):
                    # Verify only the designated K scale bytes can differ.
                    vb=(directory/(meta['sha']+'.bin')).read_bytes();va=(directory/(rr['0']['sha']+'.bin')).read_bytes()
                    off=meta['header']
                    for i,q in enumerate(plan):
                        size=meta['by_source'][i]
                        k=price[i]*p.s//2+price[i]//2;u=2*p.N*p.model.rule['heads']
                        if i in shelf.G and (mode=='IP'or i in R):
                            assert va[off:off+k]==vb[off:off+k] and va[off+k+u:off+size]==vb[off+k+u:off+size]
                        else:assert va[off:off+size]==vb[off:off+size]
                        off+=size
                    assert off==len(vb)==len(va)
                del pk
            meta=dedup[h];rr[mode]=meta
            if mode in ('CONST1','CONST12')and (h,mode)not in controls:
                pk,pos=red(directory/(meta['sha']+'.bin'),meta,p.model,mode)
                assert all(torch.equal(u,v)for pair,orig in zip(pk[1],read11.shelf_cols(shelf,plan,mode))for u,v in zip(pair,orig))
                controls[h,mode]=True
            if mode not in ('0','IP','IP1'):assert rr['0']['sha']==meta['sha']
            assert meta['bytes']==rr['0']['bytes']
        refs[name]=rr
    for lab,groups in pl['panels'].items():
        low=groups['K']+groups['V'];high=groups['H']
        sizes={refs[k]['0']['bytes']for k in low};assert len(sizes)==1
        extra=refs[high]['0']['bytes']-min(sizes)
        assert extra==p.N*min(price)*pl['d']//32
    assert refs['12']['0']['bytes']==refs['21']['0']['bytes']==refs['CF']['0']['bytes']
    for k in refs:
        if k.startswith('Jrot'):assert refs[k]['0']['bytes']==refs['J']['0']['bytes']
    return dict(files=refs,columns=shelf.columns,physical=len(dedup),bytes=sum(v['bytes']for v in dedup.values()))
def targets(pl,local):
    names={}
    for lab in pl['panels']:
        x=local['ranking'][lab]['main']['P']
        for i in set(x['hi']+x['lo']):names[pl['panels'][lab]['K'][i]]=pl['groups'][i]
    return names
def independent(p,folder,meta,codec,verify=True):
    """Independent bit slicing, endpoint gains/centroids and tail RTN check at every stored action."""
    import struct
    per=0;valid=0;pad=0;files=0
    known=set();fset=set();m=p.model
    for name,arms in meta['files'].items():
        for g,rec in arms.items():
            if rec['sha']in fset:continue
            fset.add(rec['sha']);raw=(folder/(rec['sha']+'.bin')).read_bytes()
            assert H(raw)==rec['sha'];files+=1
            magic,off,s,n,logical,dims=header(raw,m.rule)
            assert s==p.s and n==p.N and logical==p.start+p.delta
            for i,(h,d,_,bk,bv)in enumerate(dims):
                for side,bits in enumerate((bk,bv)):
                    x0=p.full[i][side]
                    assert raw[off:off+2*s*h*d]==c.blob(x0[:,:,:s])
                    off+=2*s*h*d
                    nb=c.charge(n,d,h,side,bits,codec);payload=raw[off:off+nb];off+=nb
                    if bits==16:
                        assert payload==c.blob(x0[:,:,s:]);continue
                    sig=(i,side,bits,H(payload))
                    if sig in known:continue
                    known.add(sig);per+=1;valid+=h*d*n
                    y=parse_side(payload,'cuda',h,n,d,bits,i,side,codec)
                    if codec=='rtn':
                        width,cols=(d,n*h)if side else(n,d*h)
                        ng=cols*((width+63)//64);hs=2*ng
                        params=np.frombuffer(payload,'<f2',2*ng).astype('f4').reshape(2,cols,-1,1)
                        start=2*hs;cnt=ng*64
                    else:start=2*h*(n+d);cnt=h*d*n
                    arr=np.zeros((cnt//8,8),dtype='u1')
                    for b in range(bits):
                        vals=np.frombuffer(payload,'u1',cnt//8,start+b*cnt//8)
                        for k in range(8):arr[:,k]|=((vals>>k)&1)<<b
                    if codec=='rtn':
                        last=start+8*ng*bits;assert not any(payload[last:]);pad+=len(payload)-last
                        z=x0[:,:,s:].float().cpu().numpy()
                        if not side:z=z.transpose(0,1,3,2)
                        ix=arr.reshape(cols,-1,64)
                        v=np.pad(z.reshape(cols,width),((0,0),(0,-width%64)),constant_values=np.nan).reshape(ix.shape)
                        lo=np.nanmin(v,-1,keepdims=True);hi=np.nanmax(v,-1,keepdims=True)
                        a,scale=params;st=((hi-lo)/np.float32(2**bits-1)).astype('<f2').astype('f4')
                        st[(st==0)&(hi>lo)]=2**-24
                        assert np.array_equal(scale,st)and np.array_equal(a,lo.astype('<f2').astype('f4'))
                        pred=np.where(np.isnan(v)|(scale==0),0,np.rint((v-a)/np.where(scale==0,1.,scale))).clip(0,2**bits-1)
                        assert np.array_equal(pred,ix)
                        v=torch.as_tensor((a+ix*scale).reshape(cols,-1)[:,:width],device='cuda').bfloat16()
                        rebuilt=v.reshape(1,h,n,d)if side else v.reshape(1,h,d,n).transpose(-2,-1)
                    else:
                        mu=torch.frombuffer(bytearray(payload[:2*h*d]),dtype=torch.bfloat16).to('cuda').view(1,h,1,d)
                        gain=torch.tensor(np.frombuffer(payload,'<f2',h*n,2*h*d).astype('f4'),device='cuda').view(1,h,n,1)
                        codes=torch.tensor(c.bits.codebook(bits)[arr.reshape(1,h,n,d)],device='cuda')
                        rebuilt=((codes*gain)@c.rot(d,i,side,y.device).T+mu.float()).bfloat16()
                    assert torch.equal(rebuilt,y),(i,side,bits)
            assert len(raw)==off
    return dict(archives=files,distinct_columns=per,elements=valid,extra_pad_bytes=pad)

def worktag(tag):return [t for t in ('rot','rtn')if t=='rot'or tag in 'BMQ']
@torch.no_grad()
def run(job,tag,loc='0',end='48'):
    local,full=enter();d=Path(job);d.mkdir()
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
    m=x.make_model(tag)
    if tag!='Q':
        import archive
        archive.strip(m)
    configs={tag+'_'+co:config(tag+'_'+co)for co in worktag(tag)}
    write(d/'env.json',dict(**make_env(m),schedule=ORDER,range=[loc,end]))
    import os
    for j in ORDER[int(loc):int(end)]:
        t0=clock();torch.cuda.reset_peak_memory_stats()
        p=x.get(m,j)
        z=dict(j=j,idx=p.idx,src=p.src,N=p.N,s=p.s,rope_delta=p.delta,
               image_grid=p.grid.tolist() if tag=='Q'else None,archive={},geometry={})
        for cell,(pl,cf)in configs.items():
            assert pl['glob']==m.rule['sources']['global']and m.rule['owner']==pl['owner']
            t=clock();z['archive'][cell]=package(p,pl,d,j)
            if j in (0,24):z['archive'][cell]['decode']=independent(p,d/'store'/str(j)/cell,z['archive'][cell],pl['codec'])
            z['archive'][cell]['pack_s']=clock()-t
        z['write_s']=clock()-t0
        z['questions_bound_after_archive']=utc()
        p=x.bind(p)
        z.update(hashes=[key(y)for y in p.histories()],sep=getattr(p,'sep',[]),teacher=p.teacher(),qids=[q['id']for q in p.qs])
        for turn,seq in enumerate(p.histories()):
            scores,cap=x.watch(p,seq)
            for cell,(pl,cf)in configs.items():
                t=clock()
                sh=c.Shelf(p,pl['codec']);dest=d/'geometry'/cell/f'i{j:02d}_{turn}'
                item=geom11.assemble(p,cap,1,sh,pl,cf,j,turn,dest,False,targets(pl,local['cells'][cell]))
                item.update(teacher_first=H(c.blob(scores)),seconds=clock()-t)
                write(dest.with_suffix('.json'),item)
                z['geometry'].setdefault(cell,[]).append(dict(path=dest.name,detail=item['sha'],meta=digest(dest.with_suffix('.json')),s=item['seconds']))
                del sh,item
            del cap,scores
        z['seconds']=clock()-t0;z['peak']=torch.cuda.max_memory_allocated()
        write(d/f'i{j:02d}.json',z)
        print(j,p.idx,round(z['seconds'],2),z['peak']>>20,flush=True)
        if j==25:print('4-page pilot ok',flush=True)
        del p,z
    print('completed',job)
if __name__=='__main__':run(*sys.argv[1:])