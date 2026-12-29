"""R11 §5.1 geometry reader. Pure NumPy and standard library. No answer scoring or discovery.
Each atom is a unique reader/physical-owner/bit-pair/reconstruction. Layout aliases map
to atoms, but are never counted twice in a given arm. Temporary arrays in the new job
directory are disk-backed; no Cartesian product of layouts and all pages is materialized.
"""
from __future__ import annotations
import argparse,contextlib,csv,gzip,hashlib,io,json,math,os,sys,tempfile,time
from pathlib import Path
from collections import defaultdict
import numpy as np

if not __debug__:raise RuntimeError("requires assertions")
BASE=Path(__file__).resolve().parent
ALLOW='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
CELLS=('B_rot','E_rot','M_rot','N_rot','Q_rot','B_rtn','M_rtn','Q_rtn')
DEAD=1.e-4
METRICS=('delta_vis','delta_text','delta_net','alpha','alpha_hat','alpha_hat_raw','alpha_delta',
    'mean_e','KL_in','sharpness','S','O','finite','stored_gamma','delta_ber','p_read_kl','m_minus_t',
    'm_cos','direction_cos','direction_delta','bf_energy','E0','EC','E_star','Ealpha','alpha_cost',
    'rec','space','E_read','Eideal','E32','output32_error','p_E','m_effect','optgap','astar',
    'degenerate','endpoints','saturated','shift_requested','shift_applied','rounding','delta_vis_raw',
    'delta_abs','alpha_abs','net_gain','ber_gain','ec_round','angular')
QUANTS=('delta_vis','alpha','alpha_hat','alpha_delta','mean_e','KL_in','sharpness','p_read_kl','S','O','finite',
    'E0','EC','E_star','E_read','rec','space','astar','optgap','alpha_cost','direction_cos','m_minus_t','output32_error')
SIGNED=('delta_vis','mean_e','alpha_delta','rec','net_gain','ber_gain','S','O','finite')
COMPACT=('delta_vis','alpha','alpha_hat','alpha_delta','KL_in','p_read_kl','E0','EC','E_star','rec','space','E_read',
         'alpha_cost','direction_cos','saturated','output32_error','rounding','optgap','endpoints','degenerate','sharpness')
MINI=('delta_vis','alpha_delta','E_read','E_star','rec')
def valid(p):
    p=Path(os.path.abspath(p))
    if p.resolve(strict=True)!=p:raise ValueError('redirected R11 path')
    return p
def inside(p):
    a=Path(p)
    if '..'in a.parts:raise ValueError('traversal')
    a=Path(os.path.abspath(a))
    assert a!=BASE and a.is_relative_to(BASE)
    return a
def digest(path):
    with valid(path).open('rb')as f:
        h=hashlib.sha256()
        while b:=f.read(1<<20):h.update(b)
        return h.hexdigest()
def read(path,h=None):
    data=valid(path).read_bytes()
    if h is not None:assert hashlib.sha256(data).hexdigest()==h,path.name
    return json.loads(data)
def finite(x):
    x=float(x)
    assert math.isfinite(x)
    return x
def plain(x):
    if isinstance(x,(float,np.floating)):return format(finite(x),'.10g')
    if isinstance(x,(int,np.integer)):return int(x)
    return x
class Writer:
    def __init__(self,d,files):
        self.d=d;self.files=files;self.handles={};self.tot=defaultdict(int)
    def put(self,label,line):
        if label not in self.handles:
            f=self.d/label
            if label.endswith('.gz'):
                raw=self.files.enter_context(f.open('xb'))
                z=self.files.enter_context(gzip.GzipFile(filename='',mode='wb',compresslevel=3,fileobj=raw,mtime=0))
                out=self.files.enter_context(io.TextIOWrapper(z,encoding='utf-8-sig',newline=''))
            else:out=self.files.enter_context(f.open('x',encoding='utf-8-sig',newline=''))
            cols=tuple(line);wr=csv.writer(out,lineterminator='\n');wr.writerow(cols)
            self.handles[label]=wr,cols
        wr,cols=self.handles[label]
        assert tuple(line)==cols,(label,set(line)^set(cols))
        wr.writerow([plain(t)for t in line.values()]);self.tot[label]+=1

def equivalent(name,k):
    if name=='IP'or(name=='IP1'and k==1):return 'IP'
    if (name=='CONST12'and k<=2)or(name=='CONST1'and k==1):return 'CONST12'
    return 'LS'
def shift(name,k):
    return name if k==1 and name in ('C','-C','AVG1','ORACLE')else '0'
def decode_links(plan,z):
    src=[tuple(x) for x in z['sources']]
    assert len(set(src))==len(src)
    readers=[r for r,s in enumerate(plan['owner'])if s in plan['glob']]
    assert readers==sorted(sum(plan['readers'],[]))
    assert set(z['idx'])==set(plan['layouts'])==set(z['risk'])==set(plan['reads'])
    used=set();links={}
    for layout,v in plan['layouts'].items():
        assert set(z['idx'][layout])==set(plan['reads'][layout])==set(z['risk'][layout])
        cert=plan['cert'][layout]
        assert sum(w*sum(u)for w,u in zip(plan['width'],v))==cert['cap']
        for mode,ids in z['idx'][layout].items():
            assert len(ids)==len(readers)
            for reader,ix in zip(readers,ids):
                s=plan['owner'][reader];k,w=v[s]
                assert src[ix]==(reader,s,k,w,equivalent(mode,k),shift(mode,k)),(layout,mode,src[ix])
                used.add(ix)
            links[layout,mode]=ids
    assert used==set(range(len(src)))
    return src,links
def pathset(cal,dev,cal_only=False):
    for i in range(12):yield True,i,0,cal/f'i{i:02d}.json',cal/f'c{i:02d}.npz'
    if not cal_only:
        for j in range(48):
            for turn in (0,1):
                p=dev/f'i{j:02d}_{turn}'
                yield False,j,turn,p.with_suffix('.json'),p.with_suffix('.npz')
def episodes(cal,dev,cell,plan,fit,ids,cal_only=False):
    tag,codec=cell.split('_')
    mapped={};first=None
    for iscal,j,turn,meta,blob in pathset(cal,dev,cal_only):
        a=read(meta)
        ref=ids['cal'if iscal else 'dev'][j]
        assert a['j']==j and a['turn']==turn and a['src']==ref['src']
        assert a['model']==tag and a['codec']==codec
        assert a['N']>=2 and a['s']>0 and a['err']<1.e-8
        assert a['heads']%a['kv_heads']==0
        assert a['detail']==blob.name and valid(blob).parent==valid(meta.parent)
        assert (a['rope_delta']<0 and a['heads']==28 and a['kv_heads']==4)if tag=='Q'else a['rope_delta']==0
        if iscal:
            assert 1<=a['T']<=4
            if tag!='Q':assert a['T']==ids['spec'][tag]['cal'][j]['T']
        else:
            assert a['T']==1 and ref['j']==j and ref['group']==('DEV2'if j<24 else'DEV1')
            if not turn:mapped[j]=(a['N'],a['s'],a['rope_delta'])
            else:assert mapped[j]==(a['N'],a['s'],a['rope_delta'])
        src,links=decode_links(plan,a)
        if first is None:first=(src,links,a['keys'],a['heads'],a['kv_heads'])
        else:assert first==(src,links,a['keys'],a['heads'],a['kv_heads']),'changed geometry signature inside a cell'
        yield (iscal,j,turn,meta,blob,a,src,links)

def _check_and_project(a,raw,src,links,plan,fit,is_cal,checks):
    keys=list(a['keys'])
    assert raw.shape==(len(src),a['heads'],a['T'],len(keys))and len(set(keys))==len(keys)
    assert raw.dtype.kind=='f'and np.isfinite(raw).all()
    def x(k):return raw[...,keys.index(k)]
    def err(name,v,tol=1.e-8):
        m=float(np.max(np.abs(v)));checks[name]=max(checks.get(name,0),m)
        assert m<tol,(a['j'],a['turn'],name,m)
    for n in ('E0','EC','E_star','E_read','KL_in','p_read_kl','space','alpha_cost'):
        assert x(n).min()>=-1.e-8,(n,float(x(n).min()))
    err('signed',x('delta_vis')-x('mean_e')-x('KL_in'))
    err('net',x('delta_net')-x('delta_vis')+x('delta_text'))
    err('fixed_text',x('delta_text'))
    err('action',x('delta_vis')-x('delta_vis_raw')-x('shift_applied'))
    err('alpha_change',x('alpha_hat')-x('alpha')-x('alpha_delta'))
    err('alpha_cdf',np.exp(-np.logaddexp(0,-x('ell')-x('delta_net')))-x('alpha_hat'))
    err('error_budget',x('E0')-x('rec')-x('space')-x('E_star'))
    err('projection_gap',x('EC')-x('E_star')-x('space'))
    err('clip_identity',x('identity'))
    err('alpha_gap',x('Ealpha')-x('E_star')-x('alpha_cost'))
    assert ((x('astar')>=0)&(x('astar')<=1)).all()
    if plan['codec']=='rot':err('projection',x('S')+x('O')+x('finite')-x('mean_e_raw'))
    scale=a['heads']//a['kv_heads']
    fold=fit['loo'][a['j']]if is_cal else fit['all']
    requested=x('shift_requested')
    for i,(r,s,k,v,method,ch) in enumerate(src):
        c=fold['C'][str(r)]
        if ch=='ORACLE':d=-x('delta_vis_raw')[i]
        elif ch=='AVG1':d=fold['AVG1']
        elif ch in ('C','-C'):
            d=np.repeat(np.asarray(c,dtype=np.float32).astype(float),scale)[:,None]*(1 if ch=='C'else -1)
        else:d=0.
        err('request',requested[i]-d)
        if ch in ('C','0'):err('endpoint',x('E_read')[i]-x('EC'if ch=='C'else'E0')[i])
    M=np.stack([x(k).mean((1,2))for k in ('E_read','E_star','alpha_delta','p_E','p_read_kl','KL_in')],axis=1)
    mse=(x('ratio_mse')).mean((1,2))/np.array([plan['owner'].count(row[1])for row in src])
    M[:,2]=np.square(x('alpha_delta')).mean((1,2))
    for (layout,mode),idx in links.items():
        v=a['risk'][layout][mode]
        y=np.asarray([v[k]for k in ('E','E_star','mass','alpha','ber','in_kl')])
        err('risk_mean',M[idx].mean(0)-y,1.e-7)
        err('mse',mse[idx].sum()-v['mse'])
    # Store only primitive and derived quantities needed later. No teacher activations in summaries.
    def derive(k):
        if k=='delta_abs':return abs(x('delta_vis'))
        if k=='alpha_abs':return abs(x('alpha_delta'))
        if k=='net_gain':return x('E0')-x('E_read')
        if k=='ber_gain':return x('delta_ber')-x('p_read_kl')
        if k=='ec_round':return x('EC')-x('Eideal')
        if k=='angular':return 1-x('direction_cos')
        return x(k)
    ks=tuple(k for k in METRICS if k in keys or k in ('delta_abs','alpha_abs','net_gain','ber_gain','ec_round','angular'))
    return ks,np.stack([derive(k)for k in ks],-1)

class Pool:
    def __init__(self,matrix,cols,slots,cut,cell):
        self.x=matrix
        self.cols=cols;self.labels={s:i for i,s in enumerate(cols)}
        self.slots=slots;self.cell=cell;self.cut=cut;self.sl={}
        def ix(sp):
            indices=[i for i,v in enumerate(slots)if v['subset']==sp or (sp=='DEV'and v['subset']!='CAL12')]
            if not indices:return
            assert indices==list(range(indices[0],indices[-1]+1))
            vv=slots[indices[0]:indices[-1]+1];js=np.asarray([v['j']for v in vv])
            starts=np.r_[0,1+np.flatnonzero(np.diff(js))]
            lens=np.diff(np.r_[starts,len(js)])
            self.sl[sp]=slice(indices[0],indices[-1]+1),vv,starts,lens
        for sp in ('CAL12','DEV2','DEV1','DEV'):ix(sp)

    def primary(self,x,keys):
        return np.take(x,[self.labels[m]for m in keys],axis=-1)

    def group(self,x,sp,keys=None,details=False):
        # x has shape [prediction-positions, selected readers or heads, fields]
        v,slots,begin,lens=self.sl[sp]
        cols=self.cols if keys is None else tuple(k for k in keys if k in self.labels)
        if keys is not None:x=self.primary(x,cols)
        assert x.shape[0]==len(slots)and len(x.shape)==3
        loc={k:t for t,k in enumerate(cols)}
        n=len(begin);count=x.shape[0]*x.shape[1]
        page=np.add.reduceat(x.mean(1),begin,axis=0)/lens[:,None]
        mu=page.mean(0)
        z=dict(pages=n,points=count,missing=0)
        z.update(zip(cols,mu))
        flat=x.reshape(count,len(cols))
        names=[k for k in (QUANTS if details else MINI)if k in loc]
        target=[loc[k]for k in names]
        if names:
            blocks=np.quantile(flat[:,target],[.05,.5,.95],axis=0)
            for nm,val in zip(('05','50','95'),blocks):z.update({k+'_p'+nm:a for k,a in zip(names,val)})
            if details:
                q=np.quantile(page[:,target],[.05,.5,.95],axis=0)
                for nm,val in zip(('05','50','95'),q):z.update({k+'_page'+nm:a for k,a in zip(names,val)})
        signs=[k for k in SIGNED if k in loc]
        target=[loc[k]for k in signs]
        values=x[:,:,target]
        for name,result in [('pos',values>DEAD),('neg',values<-DEAD),('near',abs(values)<=DEAD)]:
            prob=(np.add.reduceat(result.mean(1),begin,axis=0)/lens[:,None]).mean(0)
            z.update({k+'_'+name:a for k,a in zip(signs,prob)})
            if details:z.update({k+'_'+name+'_n':a for k,a in zip(signs,result.sum((0,1)))})
        if 'EC'in z and 'E_star'in z:
            z['star_over_EC']=float(z['E_star']/z['EC']) if z['EC']>1.e-12 else None
        return z,page,cols

    def strata(self,x,sp):
        _,_,starts,lens=self.sl[sp];a=x[...,self.labels['alpha']]
        s=x[...,self.labels['sharpness']]
        lo,hi=self.cut
        names=[k for k in ('delta_vis','alpha_delta','delta_abs','alpha_abs','KL_in','E0','EC','E_star',
            'E_read','rec','space','delta_ber','ber_gain','m_minus_t','direction_cos','p_E','m_effect')if k in self.labels]
        y=self.primary(x,names)
        for key,eligible in [('sharp_low',s<lo),('sharp_mid',(s>=lo)&(s<=hi)),('sharp_high',s>hi),
            ('near_text',a<=.01),('interior',(a>.01)&(a<.99)),('near_image',a>=.99)]:
            count=np.add.reduceat(eligible.sum(1),starts);keep=count>0;n=int(keep.sum());num=int(count.sum())
            z=dict(bucket=key,page_count=n,missing_pages=len(starts)-n,point_count=num,other_points=eligible.size-num)
            mu=[None]*len(names)
            if num:
                u=np.add.reduceat((y*eligible[...,None]).sum(1),starts,axis=0)
                mu=(u[keep]/count[keep,None]).mean(0)
            z.update(zip(names,mu))
            for k in ('delta_vis','alpha_delta','rec'):
                a0=x[...,self.labels[k]]
                for side,test in [('pos',a0>DEAD),('neg',a0<-DEAD),('near',abs(a0)<=DEAD)]:
                    z[k+'_'+side]=float(np.mean(np.add.reduceat((eligible&test).sum(1),starts)[keep]/count[keep]))if num else None
            yield z

    def heads(self,writer,sp,atom,x,meta,ratio):
        # Keep the compact long tables deduplicated: a reader may serve many named layouts.
        _,slots,begin,lens=self.sl[sp];H=x.shape[1]
        ks=[k for k in COMPACT if k in self.labels]
        v=self.primary(x,ks)
        page=np.add.reduceat(v,begin,axis=0)/lens[:,None,None]
        mu=page.mean(0)
        ix=[k for k in MINI if k in ks];sel=[ks.index(k)for k in ix]
        q=np.quantile(v[:,:,sel],[.05,.5,.95],axis=0)
        sig=[k for k in ('delta_vis','alpha_delta','rec')if k in ks]
        act=v[:,:,[ks.index(k) for k in sig]]
        counts=[(np.add.reduceat(u.astype(np.float64),begin,axis=0)/lens[:,None,None]).mean(0)
                for u in (act>DEAD,act<-DEAD,abs(act)<=DEAD)]
        for j in range(H):
            z=dict(**meta,q_head=j,kv_head=j//ratio,pages=len(begin),points=len(slots),missing=0)
            z.update(zip(ks,mu[j]))
            for label,val in zip(('05','50','95'),q):z.update({name+'_p'+label:y for name,y in zip(ix,val[j])})
            for label,val in zip(('pos','neg','near'),counts):z.update({name+'_'+label:y for name,y in zip(sig,val[j])})
            writer.put('heads.csv.gz',z)

    def signs(self,x,y,sp):
        _,_,begin,lens=self.sl[sp]
        a=x[...,self.labels['delta_vis']];b=y[...,self.labels['delta_vis']]
        assert a.shape==b.shape
        t=np.where(abs(a)<=DEAD,0,np.sign(a));v=np.where(abs(b)<=DEAD,0,np.sign(b))
        out=dict(points=a.size,pages=len(begin))
        for k,q in [('opposite',t*v<0),('both_negative',(t<0)&(v<0)),('both_positive',(t>0)&(v>0)),
                ('near',t*v==0),('minus_to_plus',(t<0)&(v>0)),('plus_to_minus',(t>0)&(v<0))]:
            out[k]=np.mean(np.add.reduceat(q.mean(1),begin)/lens);out[k+'_n']=q.sum()
        assert sum(out[k+'_n']for k in ('opposite','both_negative','both_positive','near'))==a.size
        for field in ('delta_vis','alpha_delta','E0','E_read','E_star','KL_in','p_read_kl'):
            values=y[...,self.labels[field]]-x[...,self.labels[field]]
            out['delta_'+field]=np.mean(np.add.reduceat(values.mean(1),begin)/lens)
        return out
    def aggregate(self,writer,src,links,plan,meta):
        groups={s:g for g,indices in enumerate(plan['groups'])for s in indices}
        ratios=meta['heads']//meta['kv_heads'];H=meta['heads']
        def atom(k):
            r,s,b,a,method,shift=src[k]
            return dict(atom=k,reader=r,owner=s,source_group=groups[s],bit=b,v_bit=a,method=method,shift=shift)
        def mapped(n,mode):
            cert=plan['cert'][n]
            return dict(cell=self.cell,model=plan['tag'],codec=plan['codec'],layout=n,rule=mode,rate=cert['net'],cap=cert['cap'],sha=cert['sha'])
        for (n,mode),idx in links.items():
            hdr=mapped(n,mode)
            for k in idx:writer.put('atom_map.csv',dict(**hdr,**atom(k),heads=H,kv_heads=meta['kv_heads'],gqa=ratios))
        for sp,(sl,slots,begin,lens) in self.sl.items():
            for k in range(len(src)):
                hdr=dict(cell=self.cell,subset=sp,**atom(k))
                x=self.x[sl,k,:,:]
                self.heads(writer,sp,k,x,hdr,ratios)
                writer.put('reader.csv.gz',dict(**hdr,**self.group(x,sp,details=True)[0]))
            for (n,mode),idx in links.items():
                hdr=dict(subset=sp,**mapped(n,mode))
                x=self.x[sl,idx,:,:]
                assert x.shape==(len(slots),len(idx),H,len(self.cols))
                v=x.reshape(len(slots),-1,len(self.cols))
                summary,arr,names=self.group(v,sp,details=True)
                same=links[n,'0']==idx
                if same: assert float(np.abs(v[...,self.labels['net_gain']]).max())<1.e-8
                summary['same_as_original']=int(same)
                summary['K1_readers']=sum(src[k][2]==1 for k in idx)
                summary['K1_owners']=len(set(src[k][1]for k in idx if src[k][2]==1))
                summary['eligible_readers']=len(idx)
                summary['degenerate_n']=int(np.count_nonzero(v[...,self.labels['degenerate']]))
                summary['saturated_n']=int(np.count_nonzero(v[...,self.labels['saturated']]))
                summary['endpoint_n']=int(np.count_nonzero(v[...,self.labels['endpoints']]))
                summary['zero_denominator_n']=int(np.count_nonzero(v[...,self.labels['EC']]<=1.e-12))
                delta=v[...,self.labels['delta_vis']];da=v[...,self.labels['alpha_delta']]
                summary['sign_conflict']=int(np.count_nonzero((np.abs(delta)>DEAD)&(np.abs(da)>DEAD)&(delta*da<0)))
                summary['visible_move_near_alpha']=int(np.count_nonzero((np.abs(delta)>DEAD)&(np.abs(da)<=DEAD)))
                writer.put('layout.csv',dict(**hdr,**summary))
                if sp!='DEV':
                    for slot,mu,count in zip(begin,arr,lens):
                        q=slots[slot]
                        row=dict(**hdr,j=q['j'],N=q['N'],s=q['s'],rope_delta=q['rope_delta'],predictions=count,points=count*H*len(idx))
                        row.update(zip(names,mu))
                        y=v[slot:slot+count,:,:].reshape(-1,len(self.cols))
                        qs=[k for k in MINI if k in self.labels]
                        values=np.quantile(y[:,[self.labels[k]for k in qs]],[.05,.5,.95],axis=0)
                        for label,val in zip(('05','50','95'),values):row.update({k+'_p'+label:a for k,a in zip(qs,val)})
                        for k in ('delta_vis','alpha_delta','rec'):
                            a=y[:,self.labels[k]]
                            row.update({k+'_pos':np.mean(a>DEAD),k+'_neg':np.mean(a<-DEAD),k+'_near':np.mean(abs(a)<=DEAD)})
                        writer.put('pages.csv.gz',row)
                        if sp!='CAL12':
                            for npos in range(slot,slot+count):
                                header=slots[npos]
                                qv=v[npos]
                                byturn=dict(**hdr,j=header['j'],turn=header['turn'],N=header['N'],s=header['s'],rope_delta=header['rope_delta'],points=len(qv))
                                subset=['delta_vis','alpha','alpha_hat','alpha_delta','E0','EC','E_star','E_read','rec','space','KL_in','p_read_kl','direction_cos','saturated']
                                byturn.update(zip(subset,self.primary(qv,subset).mean(0)))
                                writer.put('turns.csv.gz',byturn)
                for st in self.strata(v,sp):writer.put('strata.csv.gz',dict(**hdr,**st))
                touched=defaultdict(list)
                for position,k in enumerate(idx):
                    r,s,b,a,_,_=src[k]
                    touched['group',groups[s]].append(position)
                    touched['K',b].append(position)
                    touched['V',a].append(position)
                for (kind,ident),positions in touched.items():
                    w=x[:,positions,:,:].reshape(len(slots),-1,len(self.cols))
                    z=self.group(w,sp,COMPACT)[0]
                    writer.put('group_bit.csv.gz',dict(**hdr,dimension=kind,value=ident,readers=len(positions),**z))
                if sp=='DEV':
                    for field,side in [('delta_vis','min'),('delta_vis','max'),('rec','min'),('rec','max'),('space','max'),('E_star','max'),('alpha_cost','max'),('alpha_abs','max'),('output32_error','max')]:
                        a=x[...,self.labels[field]]
                        ix=np.unravel_index((a.argmax()if side=='max'else a.argmin()),a.shape)
                        k,h=idx[ix[1]],int(ix[2]);slot=slots[ix[0]]
                        sample=x[ix]
                        z=dict(**hdr,field=field,extreme=side,j=slot['j'],turn=slot['turn'],pos=slot['pos'],q_head=h,kv_head=h//ratios,
                               N=slot['N'],s=slot['s'],rope_delta=slot['rope_delta'],**atom(k))
                        z.update(zip(self.cols,sample));writer.put('extremes.csv.gz',z)
                if mode=='0'and plan['codec']=='rot':
                    for alt in ('IP','IP1','CONST12','CONST1'):
                        if (n,alt)not in links:continue
                        z=self.x[sl,links[n,alt],:,:]
                        assert z.shape==x.shape
                        for (kind,ident),positions in list(touched.items())+[(('all',-1),list(range(len(idx))))]:
                            if kind=='V':continue
                            a=x[:,positions].reshape(len(slots),-1,len(self.cols));b=z[:,positions].reshape(a.shape)
                            writer.put('gain_pairs.csv.gz',dict(**hdr,comparison=alt,dimension=kind,value=ident,**self.signs(a,b,sp)))
                del x,v
            print('site and layout tables',self.cell,sp,len(src),len(links),flush=True)

def run(job,cell,cal_dir,dev_dir=None):
    t0=time.monotonic()
    if cell not in CELLS:raise ValueError('unexpected cell')
    cal=valid(inside(cal_dir));dev=valid(inside(dev_dir))if dev_dir is not None else None
    cal_only=dev is None
    tag,codec=cell.split('_')
    assert cal.is_dir()
    if not cal_only:
        assert dev.is_dir() and dev.name==cell and dev.parent.name=='geometry'
    locked=valid(BASE/'layouts.lock.json')
    item=read(locked)['cells'][cell]
    folder=BASE/'layouts'/cell
    plan=read(folder/'plan.json',item['plan']);fit=read(folder/'calibration.json',item['table'])
    assert plan['unit']==cell and plan['tag']==tag and plan['codec']==codec
    cut=fit['cuts'];assert len(cut)==2 and cut[0]<=cut[1] and fit['dead']==DEAD
    assert len(fit['loo'])==12
    ids=read(BASE.parents[1]/'R10/allow10.json',ALLOW)
    assert len(ids['cal'])==12 and len(ids['dev'])==48
    assert len({k['parent']for k in ids['dev']+ids['cal']})==60
    d=inside(job);assert d.resolve()==d
    d.mkdir(exist_ok=False,parents=True)
    assert valid(d)==d
    checks={};slots=[];reader_ids=None;order=None;inputs=[]
    totals=0;used=0;records=0
    with tempfile.TemporaryDirectory(dir=d)as scratch,contextlib.ExitStack()as stack:
        out=Writer(d,stack)
        data=Path(scratch)/'atoms.f64'
        with data.open('xb')as sink:
            for iscal,j,turn,meta,blob,a,src,links in episodes(cal,dev,cell,plan,fit,ids,cal_only):
                cal_set='CAL12'if iscal else ids['dev'][j]['group']
                data_hash=digest(blob);assert data_hash==a['sha']
                with np.load(blob,allow_pickle=False)as archive:
                    assert archive.files==['a']
                    raw=archive['a']
                keys,values=_check_and_project(a,raw,src,links,plan,fit,iscal,checks)
                if order is None:order=keys;reader_ids=src
                assert keys==order and src==reader_ids
                block=values.transpose(2,0,1,3).copy(order='C')
                sink.write(memoryview(block).cast('B'))
                start=len(slots)
                for pos in range(a['T']):
                    label=dict(cell=cell,subset=cal_set,j=j,src=a['src'],turn=turn,pos=pos,
                        q_heads=a['heads'],KV_heads=a['kv_heads'],N=a['N'],s=a['s'],rope_delta=a['rope_delta'])
                    out.put('slots.csv',dict(row=len(slots),**label));slots.append(label)
                for v in a['K_V_restore']:
                    arm=v['layout'];reader=v['reader'];owner=plan['owner'][reader]
                    current=plan['layouts'][arm][owner]
                    ix=next(i for i,item0 in enumerate(plan['groups'])if owner in item0)
                    key0,key1,key2,base=v['values']
                    assert abs(key2)<1.e-10
                    out.put('restore.csv',dict(cell=cell,subset=cal_set,j=j,turn=turn,layout=arm,rate=plan['cert'][arm]['net'],
                      rule=v['mode'],reader=reader,owner=owner,source_group=ix,K=current[0],V=current[1],E_BF_K=key0,E_BF_V=key1,E_BF_both=key2,
                      E_original=base,gain_K=base-key0,gain_V=base-key1,gain_both=base-key2))
                inputs.append(dict(file=meta.relative_to(BASE).as_posix(),sha=digest(meta),detail=blob.relative_to(BASE).as_posix(),npz_sha=data_hash,
                    slots=[start,len(slots)],n_atoms=len(src),n_heads=a['heads'],T=a['T'],j=j,turn=turn,subset=cal_set))
                totals+=a['T']*len(src)*a['heads'];used+=a['T']*sum(len(v)for v in links.values())*a['heads']
                records+=1
                if records in (1,12,60,108):print('checked',cell,records,'records,',totals,'unique points,',used,'mapped',flush=True)
                del raw,block,values
        assert records==(12 if cal_only else 108)
        shape=(len(slots),len(src),a['heads'],len(order));nbytes=math.prod(shape)*8
        assert data.stat().st_size==nbytes
        mm=np.memmap(data,mode='r',shape=shape,dtype=np.float64)
        p=Pool(mm,order,slots,cut,cell)
        p.aggregate(out,src,links,plan,a)
        emitted=dict(out.tot);del p;del mm
    files={k:dict(rows=n,bytes=(d/k).stat().st_size,sha=digest(d/k))for k,n in emitted.items()}
    summary=dict(cell=cell,model=tag,codec=codec,CAL_only=cal_only,protocol='R11 5.1',allow=ALLOW,
         plan=item['plan'],calibration=item['table'],layouts_lock=digest(locked),script=digest(__file__),cut=cut,
         keys=order,point_shape=shape,unique=totals,expanded=used,checks=checks,files=files,elapsed=time.monotonic()-t0,
         weighting='equal positions and mapped query heads per effective reader then equal readers and pages. Subset bins omit empty pages and count them. pXX is raw read-point quantile; pageXX is quantile of equal-page means.',
         recovered_fields='E0, EC, E_star use same K/V decoder and its possible K1 bias. For the chosen rule use E_read and p_read_kl. E_star is local to that decoder and the uniform correction family.',
         sources='Use atom_map.csv joined on atom, layout and rule. Heads are zero-based and contiguous within KV head. Each direct intervention has delta_text equal to zero on the frozen reference.',
         inputs=inputs)
    with (d/'summary.json').open('x',encoding='utf8')as f:json.dump(summary,f,ensure_ascii=False,allow_nan=False)
    print('completed',cell,round(summary['elapsed'],1),sum(v['bytes']for v in files.values()),flush=True)
    return summary
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job')
    parser.add_argument('cell',choices=CELLS)
    parser.add_argument('cal_dir')
    parser.add_argument('dev_dir',nargs='?')
    args=parser.parse_args()
    run(args.job,args.cell,args.cal_dir,args.dev_dir)
