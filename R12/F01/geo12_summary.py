"""R12 common-query CPU reduction. NumPy only. Explicit input list, no dataset reads.
summarize({'B_rot':'jobs/<job>',...}, 'results/geometry') from F01.
Per-cell jobs may alternatively be a list of 48 names or a j -> job mapping.
"""
from __future__ import annotations
import csv,gzip,hashlib,io,json,math,re,sys,os,time
from collections import defaultdict
from pathlib import Path
import numpy as np
if not __debug__:raise RuntimeError('requires assertions')

ROOT=Path(__file__).resolve().parent
GROUPS={'B':[[4],[9],[14]],'E':[[5],[11],[17],[23]],'N':[[4],[9],[14],[19]],
        'M':[[4],[9],[14],[19]],'Q':[list(range(i,i+4))for i in range(0,28,4)]}
CELLS=tuple(t+'_'+c for t in 'BENMQ'for c in (['rot','rtn']if t in 'BMQ'else ['rot']))
QUANT=('bias','mae','delta_vis','bern','KL_in','E','E_proj_head','beta','E_parallel','E_orthogonal')
GRID=(.25,.5,.8,1.,1.125,1.25,1.5,1.75,2.)
ALG=('V_normal_eq','V_poly_check','V_inner_check','delta_check','beta_polar','beta_check','fp64_ratio')
def outpath(job):
    base=(ROOT/Path(job)).absolute()
    if not base.is_relative_to(ROOT)or base.resolve()!=base or base==ROOT:raise ValueError('use an F01-local path')
    return base
def rawpath(job,cell,j,layout):
    if isinstance(job,dict):job=job[j]if j in job else job[str(j)]
    elif isinstance(job,(list,tuple)):job=job[j]
    base=outpath(job)
    assert base.is_relative_to(ROOT/'jobs')
    path=base/'geo'/cell/f'j{j:02d}'/(layout+'.npz')
    assert path.resolve(strict=True)==path
    return path,base.name
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':'),sort_keys=True).encode()).hexdigest()

class Output:
    def __init__(self,path):
        self.path=path;path.mkdir(parents=True,exist_ok=False)
        self.opened={};self.count=defaultdict(int)
    def write(self,file,row):
        if file not in self.opened:
            raw=(self.path/file).open('xb')
            z=gzip.GzipFile(filename='',mode='wb',compresslevel=3,mtime=0,fileobj=raw)if file.endswith('.gz')else raw
            f=io.TextIOWrapper(z,encoding='utf8',newline='')
            w=csv.writer(f,lineterminator='\n')
            w.writerow(row.keys());self.opened[file]=w,f,raw,tuple(row.keys())
        w,f,raw,header=self.opened[file];assert tuple(row.keys())==header
        w.writerow(row.values());self.count[file]+=1
    def close(self):
        for _,f,raw,_ in self.opened.values():f.close();raw.close()
        return {n:dict(rows=c,sha=sha(self.path/n))for n,c in self.count.items()}

def derive(means,cols,N):
    a=dict(zip(cols,map(float,means)))
    # Near-zero d² and A have no effect on ratios. Keep their energies.
    den=a['d2_ok'];u=a['V_num_ok'];v=a['K_num_ok'];A=a['A_valid']
    ans=dict(beta_weighted=a['A_weight']/A if A>0 else None,b_V=None,b_K=None,b_star=None,b_bounded=None,
         b_grid=None,V_star_E=None,V_bounded_E=None,V_grid_E=None,
         n_near_d2=round(N*a['V_zero']),n_near_A=round(N*a['A_zero']),
         V_actual_gain=a['V_E0']-a['V_E_fit'],V_ideal_gain=a['V_E0']-a['V_E_ideal'],
         bias_pp=100*a['bias'],mae_pp=100*a['mae'])
    if den>0:
        b=1.+(u+v)/den
        c=float(np.clip(b,GRID[0],GRID[-1]))
        g=min(GRID,key=lambda x:(abs(b-x),abs(x-1),x))
        f=lambda y:a['V_E0']-2*(y-1)*(u+v)+(y-1)**2*den
        ans.update(b_star=b,b_bounded=c,b_grid=g,b_V=u/den,b_K=v/den,V_star_E=f(b),
                   V_bounded_E=f(c),V_grid_E=f(g))
    assert all(x is None or np.isfinite(x)for x in ans.values())
    return {**a,**ans}

def proof(a,x,tag,layout,j,cell):
    assert a['cell']==cell and a['j']==j and a['layout']==layout and a['scope']=='GLOBAL'
    assert a['split']==('DEV2'if j<24 else'DEV1')
    assert len(a['history'])==2 and a['archive_sha']
    gp=a['groups'];labels=a['labels']
    assert gp==(list(range(len(GROUPS[tag])))if layout in ('12','21')else [int(layout[5:])])
    assert sorted(a['sources'])==sorted([s for i in gp for s in GROUPS[tag][i]])
    assert all(s in GROUPS[tag][g]for s,g in zip(a['owners'],a['reader_group']))
    assert set(a['owners'])==set(a['sources']) and len(set(a['readers']))==len(a['readers'])
    assert len(labels)==len(set(labels)) and {'BF','00','01','10','11','ISO_L','ISO_P','BFK_L','BFK_P'}.issubset(labels)
    if cell.endswith('_rot')and layout.startswith('A22_K'):
        assert {'G','ISO_G','C2_GL','C2_LG','C2_BL','C2_BG'}.issubset(labels)
    if cell.endswith('_rot')and layout in ('12','21'):assert {'G','C1_GL','C1_LG'}.issubset(labels)
    if cell.endswith('_rtn'):assert {'C','ISO_C'}.issubset(labels)
    cols=a['fields']
    assert x.shape==(2,len(a['readers']),len(labels),a['heads'],len(cols))
    assert len(cols)==len(set(cols))and x.dtype==np.float64 and np.isfinite(x).all()
    f=lambda k:x[...,cols.index(k)]
    assert f('E')[:,:,labels.index('BF')].max()<1.e-12
    assert f('fp32_ratio').max()<=1.
    for k in ALG:assert f(k).max()<=1.e-10
    np.testing.assert_allclose(f('E_parallel')+f('E_orthogonal'),f('E'),atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(f('bias'),f('alpha_read')-f('alpha'),atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(f('V_diag')+f('V_cross'),f('V_num'),atol=1e-10,rtol=1e-10)
    for k in ('00','10','BFK_L','G','C'):
        if k in labels:
            ix=labels.index(k)
            np.testing.assert_allclose(f('E')[:,:,ix],f('V_E0')[:,:,ix],atol=1.e-10,rtol=1.e-10)
    for k in ('01','11','BFK_P'):
        ix=labels.index(k)
        np.testing.assert_allclose(f('E')[:,:,ix],f('V_E_fit')[:,:,ix],atol=1.e-10,rtol=1.e-10)
    if 'C'in labels and a['bits']=='21':
        np.testing.assert_allclose(f('E')[:,:,labels.index('00')],f('E')[:,:,labels.index('C')],atol=1.e-10,rtol=1.e-10)
    for k in ('QK_fp32_err','fp32_vs_fp64','fp32_ratio','fp64_ratio'):
        np.testing.assert_allclose(f(k).max(),a['audit'][k]['max'],atol=1.e-12,rtol=0)

def signature(a):
    return [a[k]for k in ('version','groups','bits','readers','owners','reader_group','labels','rules',
                            'gains','heads','kv_heads','fields','row_fields','row_summary')]

def strata(tag,a,g):
    if tag=='Q':return 'Q'
    return 'single'if a['reader_group'].count(g)==1 else'shared'
def info(a,g,mask):
    tag=a['cell'].split('_')[0]
    owners=','.join(str(s)for s in GROUPS[tag][g])
    mapping=','.join(str(r)for r,v in zip(a['readers'],a['reader_group'])if g==v)
    return dict(cell=a['cell'],scope='GLOBAL',panel='A22'if a['layout'].startswith('A22')else'uniform',
        layout=a['layout'],group=g,owners=owners,readers=mapping,stratum=strata(tag,a,g),
        background='ISO'if mask.startswith('ISO_')else'fixed_teacher',mask=mask,
        donor=''.join(a['rules'][a['labels'].index(mask)][1:4]),impl='FP32_QK_FP64',
        k_gain=a['gains'][0],v_gain=a['gains'][1])

def one(job,cell,layout,out,seens,trigger):
    tag,codec=cell.split('_')
    spatial={};points=[];manifest=[];parent=[];first=None
    for j in range(48):
        path,job_id=rawpath(job,cell,j,layout)
        with np.load(path,allow_pickle=False)as ds:
            a=json.loads(str(ds['meta']));x=ds['data'];raw=ds['row_stats']
        proof(a,x,tag,layout,j,cell)
        if j==0:first=signature(a)
        else:assert first==signature(a),'changed experiment metadata'
        assert raw.shape==(len(a['sources']),2,a['kv_heads'],4,len(a['row_fields']))and np.isfinite(raw).all()
        hist=digest(a['history']);key=tag,j
        support=(hist,a['N'],a['s'],a['logical'])
        if key in seens:assert support==seens[key]
        else:seens[key]=support
        ident=dict(cell=cell,layout=layout,anonymous_parent=j,split=a['split'],execution_id=job_id,
             archive_sha=a['archive_sha'],history_sha=hist,sha=sha(path))
        out.write('geo12_manifest.csv',dict(**ident,N=a['N'],prefix=a['s'],logical=a['logical'],
            readpoints=math.prod(x.shape[:-1]),no_visual=a['empty_visual'],no_text=a['empty_text']))
        for k,loc in a['audit'].items():out.write('geo12_worst.csv.gz',dict(**ident,metric=k,**loc))
        for ii,s in enumerate(a['sources']):
            for side in (0,1):
                for h in range(a['kv_heads']):
                    z=raw[ii,side,h]
                    vals={k+'_'+suffix:z[w,c]for w,suffix in enumerate(a['row_summary'])
                         for c,k in enumerate(a['row_fields'])}
                    out.write('geo12_shrink.csv.gz',dict(**ident,owner=s,side='KV'[side],
                        bit=a['bits'][side],kv_head=h,N=a['N'],**vals))
        manifest.append(ident)
        cols=a['fields'];labels=a['labels']
        # For fixed support, means over query heads and readers commute. Group weights
        # are applied only after averaging all actual readers in each group.
        groups=[]
        for g in a['groups']:
            ridx=np.flatnonzero(np.array(a['reader_group'])==g)
            y=x[:,ridx,:,:,:]
            n=len(ridx)*a['heads']
            block=y.mean((1,3))
            groups.append(block)
            ix=[cols.index(k)for k in QUANT]+[cols.index('A_zero')]
            spatial.setdefault(g,[]).append(np.take(y,ix,axis=-1).transpose(2,0,1,3,4).reshape(len(labels),2*n,len(ix)))
            for k,label in enumerate(labels):
                pref=info(a,g,label)
                row=derive(block[:,k].mean(0),cols,n*2)
                token=dict(anonymous_parent=j,split=a['split'],execution_id=job_id,
                    archive_sha=a['archive_sha'],history_sha=hist)
                out.write('geo12_pages.csv.gz',dict(**pref,**token,n_points=n*2,**row))
                for turn in (0,1):
                    out.write('geo12_turns.csv.gz',dict(**pref,**token,turn=turn,n_points=n,
                        **{f:block[turn,k,cols.index(f)]for f in ('E','bias','mae','bern','KL_in','E_proj_head','E_proj_joint',
                          'A','A_valid','A_weight','E_parallel','E_orthogonal','d2_ok','V_num_ok','K_num_ok')}))
            if codec=='rot'and layout.startswith('A22_K'):
                v=block.mean(0)[:,cols.index('E')]
                trigger[tag,g,strata(tag,a,g)].append([v[labels.index('ISO_L')],v[labels.index('ISO_G')]])
        parent.append(np.stack(groups))
    # [parent,physical_group,teacher_turn,rule,field]
    y=np.stack(parent);assert y.shape[:3]==(48,len(a['groups']),2)
    sp={g:np.stack(v)for g,v in spatial.items()}
    for subset,sl in [('DEV',slice(None)),('DEV2',slice(0,24)),('DEV1',slice(24,48))]:
        n=len(y[sl])
        for k,label in enumerate(labels):
            for slot,g in enumerate(a['groups']):
                pref=info(a,g,label);values=y[sl,slot,:,k,:].mean((0,1))
                w=sp[g][sl,k].reshape(-1,len(QUANT)+1)
                aux=derive(values,cols,len(w))
                page=y[sl,slot,:,k,:].mean(1)
                out.write('geo12_groups.csv',dict(**pref,subset=subset,n=n,n_points=len(w),**aux))
                for col,name in enumerate(QUANT):
                    obs=w[:,col]
                    if name=='beta':obs=obs[w[:,-1]==0]
                    q=np.quantile(obs,[.05,.5,.95])if len(obs)else [None]*3
                    # beta per parent is energy weighted; do not average invalid ratios.
                    if name=='beta':
                        den=page[:,cols.index('A_valid')];keep=den>0
                        v=page[keep,cols.index('A_weight')]/den[keep]
                    else:v=page[:,cols.index(name)]
                    pq=np.quantile(v,[.05,.5,.95])if len(v)else[None]*3
                    out.write('geo12_distribution.csv.gz',dict(**pref,subset=subset,field=name,n_points=len(obs),
                        n_omitted=len(w)-len(obs),negative=int((obs<0).sum()),zero=int((obs==0).sum()),positive=int((obs>0).sum()),
                        q05=q[0],median=q[1],q95=q[2],pages=len(v),page05=pq[0],page50=pq[1],page95=pq[2]))
            if layout in ('12','21'):
                # Equal groups, then equal parent pages. Direct counts come from unique points.
                cols0=y[sl,:,:,k,:].mean((0,1,2))
                w=np.concatenate([sp[g][sl,k].reshape(-1,len(QUANT)+1)for g in a['groups']])
                row=derive(cols0,cols,len(w))
                sizes=np.array([sp[g][sl,k].shape[2]for g in a['groups']])
                for key,field in [('n_near_A','A_zero'),('n_near_d2','V_zero')]:
                    rates=y[sl,:,:,k,cols.index(field)].mean((0,2))
                    row[key]=int(np.rint(n*(rates@sizes)))
                out.write('geo12_uniform.csv',dict(cell=cell,layout=layout,mask=label,subset=subset,n=n,
                     n_points=len(w),group_count=len(a['groups']),**row))
    return digest(manifest)

def trigger_table(data,out):
    # ISO tests use BF V and independently replayed teacher q for all arms.
    # The remaining half of trigger D is R_F from the network, outside this script.
    by=defaultdict(lambda:defaultdict(list))
    for (tag,g,stratum),arr in data.items():
        z=np.asarray(arr,dtype=float);assert z.shape==(48,2)
        by[stratum][tag].append(z)
    results={}
    for stratum,models in by.items():
        v=np.mean([np.mean(groups,0)for groups in models.values()],axis=0)
        assert v.shape==(48,2)
        delta=v[:,1]-v[:,0]
        results[stratum]=dict(DEV=float(delta.mean()),DEV2=float(delta[:24].mean()),
            DEV1=float(delta[24:].mean()),n_models=len(models),n_groups=sum(map(len,models.values())))
        for j,x in enumerate(v):
            out.write('geo12_ISO.csv',dict(stratum=stratum,anonymous_parent=j,
                    split='DEV2'if j<24 else'DEV1',E_L=x[0],E_G=x[1],E_G_minus_L=delta[j]))
    return results

def summarize(jobs,dest,*,cells=CELLS):
    """Full run unless a list of cells is explicitly requested for development."""
    assert len(set(cells))==len(cells)>0 and set(cells).issubset(CELLS)
    assert set(jobs)==set(cells)
    start=time.monotonic();base=outpath(dest);out=Output(base)
    trigger=defaultdict(list);seen={};receipts={}
    for cell in cells:
        ng=len(GROUPS[cell[0]])
        names=['12','21']+[f'A22_{role}{g}'for role in ('K','V')for g in range(ng)]
        receipts[cell]={}
        for layout in names:
            receipts[cell][layout]=one(jobs[cell],cell,layout,out,seen,trigger)
        print('finished geometry',cell,len(names),'layouts',flush=True)
    d=trigger_table(trigger,out)
    if set(cells)==set(CELLS):
        assert {k:r['n_groups']for k,r in d.items()}=={'single':11,'shared':4,'Q':7}
    result=dict(complete=set(cells)==set(CELLS),cells=list(cells),hashes=receipts,iso_delta=d,files=out.close(),
          seconds=time.monotonic()-start,script_sha=sha(Path(__file__)),scope='fixed BF teacher; no score or label inputs',
          notes='E in unnormalized units. ISO_G - ISO_L uses BF target V. Only this part of trigger D is computed. Compare separately with R_F.')
    with (base/'geo12_receipt.json').open('x',encoding='utf8')as f:json.dump(result,f,indent=2,allow_nan=False)
    return result
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('jobs_json',help='JSON string mapping cell to jobs/<job> or a 48-entry list')
    p.add_argument('dest')
    args=p.parse_args()
    print(summarize(json.loads(args.jobs_json),args.dest)['iso_delta'])

