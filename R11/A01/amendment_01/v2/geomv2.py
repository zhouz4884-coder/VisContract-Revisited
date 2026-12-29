"""R11 amendment 01 v2 §5. Pure CPU. Run from A01, no score inputs.
CAL_FIT uses the frozen 12-page table at all CAL read points. CAL_LOO uses each
held-out table. DEV uses each of two BF teacher first-token queries per parent.
"""
from __future__ import annotations
import os,sys
sys.dont_write_bytecode=True
for thread in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[thread]='1'
from pathlib import Path
import argparse,csv,gzip,hashlib,io,json,math,re,shutil,time
from datetime import datetime,timezone
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'kit'),str(ROOT)]
import gsummary11 as G
from choice_check import bias_parts
from geomv2_fit import fit_nested,rounded,validate,sig,bern

if not __debug__:raise RuntimeError('assertions required')
CELLS=('Q_rot','Q_rtn','B_rot','B_rtn','E_rot','N_rot','M_rot','M_rtn')
BANK={'B':'BankB2','N':'BankN','M':'BankM','E':'BankE','Q':'BankQ'}
assert set(CELLS)==set(G.CELLS)
ENC=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
SIG=lambda x:hashlib.sha256(ENC(x).encode('utf8')).hexdigest()
def stamp():
    return datetime.now(timezone.utc).isoformat()
def checked(value):
    assert isinstance(value,str)and re.fullmatch('[0-9a-f]{64}',value)
    return value
def bind(name):
    assert re.fullmatch('geomv2_[a-zA-Z0-9_]+',name)
    p=HERE/name
    assert p.resolve()==p
    return p
def sources():
    files={'choice_check.py':HERE/'choice_check.py','amendment.md':HERE/'amendment.md',
        'reference':ROOT/'kit/r11_reference.py','goal':ROOT/'kit/R11_Goal.md',
        'summary_code':ROOT/'gsummary11.py','layout_lock':ROOT/'layouts.lock.json',
        'geometry_code':ROOT/'geom11.py','calibration_code':ROOT/'fit11.py','bank_code':ROOT/'bank11.py',
        'script':HERE/'geomv2.py','fit':HERE/'geomv2_fit.py'}
    h={k:G.digest(p)for k,p in files.items()}
    assert h['goal']=='fc03ffcb79075f501ce8dbd58d0f370be0c91268e2b37afaf30f66df1b736594'
    assert h['reference']=='2efef874a9feaf8ba9f43cf38d9b8f5fdcc6f6eb82368251d771be08f5cfbb41'
    return h
class Sink:
    def __init__(self,folder):
        self.path=folder;self.handles={};self.count={}
    def put(self,name,row):
        if name not in self.handles:
            f=(self.path/name).open('xb')
            z=gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=3)if name.endswith('.gz')else f
            h=io.TextIOWrapper(z,encoding='utf8',newline='')
            writer=csv.writer(h,lineterminator='\n');writer.writerow(row.keys())
            self.handles[name]=(writer,h,f,tuple(row))
            self.count[name]=0
        writer,h,f,keys=self.handles[name]
        assert keys==tuple(row),(name,set(keys)^set(row))
        for val in row.values():
            if isinstance(val,(float,np.floating)):assert np.isfinite(val),name
        writer.writerow(row.values());self.count[name]+=1
    def digest(self):
        result={}
        for k,(_,h,f,keys)in self.handles.items():
            h.close();f.close()
            result[k]=dict(sha=G.digest(self.path/k),rows=self.count[k])
        return result
    def reuse(self,path,files):
        for k,f in files.items():
            assert k in ('geometry_only.csv','bias_components.csv')or re.fullmatch(r'geomv2_[a-z0-9_]+\.csv(\.gz)?',k)
            x=path/k
            assert G.digest(x)==f['sha']
            with (gzip.open(x,'rt',encoding='utf8',newline='')if k.endswith('.gz')else x.open('r',encoding='utf8',newline=''))as file:
                for row in csv.DictReader(file):self.put(k,row)
            assert self.count[k]==f['rows']

def record(checks,k,a,b,tol=1.e-8):
    m=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    checks[k]=max(checks.get(k,0.),m)
    assert m<tol,(k,m,tol)

def erra(alpha,a,tm2,dm2,dist2):
    # ||alpha*(m-t)-a*(mhat-t)||² via 2(m-t)'(mhat-t) = tm²+dm²-dist².
    return alpha*alpha*tm2+a*a*dm2-alpha*a*(tm2+dm2-dist2)

# Data retained at each atom. Secondary probabilities and endpoint indicators use
# the same visible positions as the original, no selection on the value of alpha.
METRICS=('bias_pp','mae_pp','partition_kl_nat','E_read','E_star','delta_vis','alpha','alpha_read',
    'teacher_saturated','read_saturated','projection_boundary','projection_degenerate',
    'C_boundary_on_K1_contribution','K1_active','bf_energy','delta_vis_raw','KL_in','requested','applied')
POS={k:i for i,k in enumerate(METRICS)}
def recover(a,raw,src,link,fit,j,mode,checks,grid):
    keys=a['keys'];H=a['heads'];K=a['kv_heads'];T=a['T'];ratio=H//K
    assert raw.shape==(len(src),H,T,len(keys)) and raw.dtype==np.float64 and np.isfinite(raw).all()
    def read(k):return raw[...,keys.index(k)]
    ell=read('ell');alpha=read('alpha');dv=read('delta_vis_raw');z=ell+dv
    record(checks,'alpha_teacher',sig(ell),alpha)
    record(checks,'alpha_nonshift',sig(z),read('alpha_hat_raw'))
    record(checks,'fixed_text',read('delta_text'),0.)
    record(checks,'within_visual',read('mean_e_raw')+read('KL_in'),dv)
    assert np.all(read('E_star')>=0) and np.all(read('delta_norm')>=0)
    if grid is not None and mode=='CAL_LOO':
        for i in link['12','0']:
            r=src[i][0]
            for h in range(K):
                xa,xb=grid[j][r,h]
                record(checks,'bf_input',ell[i].reshape(K,-1)[h],xa)
                record(checks,'raw_input',z[i].reshape(K,-1)[h],xb)
    fold=fit['loo'][j]if mode=='CAL_LOO'else fit['all']
    req=np.zeros_like(ell)
    bound=np.zeros_like(ell)
    active=np.zeros_like(ell)
    table={int(k):np.repeat(np.asarray(v),ratio)[:,None]for k,v in fold['C'].items()}
    hits={(r['layer'],r['kv']):int(r['boundary'])for r in fold['rows']}
    bounds={r:np.repeat([hits[r,h]for h in range(K)],ratio)[:,None]for r in table}
    for i,(r,s,k,v,decoder,shift)in enumerate(src):
        if k==1:
            active[i]=1;bound[i]=bounds[r]
        if shift=='C':req[i]=table[r]
        elif shift=='-C':req[i]=-table[r]
        elif shift=='AVG1':req[i]=fold['AVG1']
        elif shift=='ORACLE':req[i]=-dv[i]
        else:assert shift=='0'
    applied=rounded(req)
    ah=sig(z+applied)
    kl=bern(ell,z+applied)
    m2=read('m_minus_t')**2;d2=read('delta_norm');dif=read('direction_delta')
    E=erra(alpha,ah,m2,d2,dif)
    record(checks,'geometry_Estar',erra(alpha,read('astar'),m2,d2,dif),read('E_star'))
    assert float((E-read('E_star')).min())>=-1.e-8
    if mode!='CAL_FIT':
        record(checks,'request',req,read('shift_requested'))
        record(checks,'bf16_apply',applied,read('shift_applied'))
        record(checks,'alpha_read',ah,read('alpha_read'))
        record(checks,'partition_KL',kl,read('p_read_kl'))
        record(checks,'reconstructed_E',E,read('E_read'))
        record(checks,'delta_vis',dv+applied,read('delta_vis'))
        ah=read('alpha_read');kl=read('p_read_kl');E=read('E_read')
    else:
        # Raw, CONST and IP are identical across fit folds. Keep original values.
        ifold=np.array([row[-1]not in ('C','-C','AVG1')for row in src])
        record(checks,'fit_unchanged_E',E[ifold],read('E_read')[ifold])
        E[ifold]=read('E_read')[ifold];ah[ifold]=read('alpha_read')[ifold];kl[ifold]=read('p_read_kl')[ifold]
    e=ah-alpha
    record(checks,'teacher_saturation',((alpha<=.01)|(alpha>=.99)).astype(float),read('saturated'))
    fields=[100*e,100*abs(e),kl,E,read('E_star'),dv+applied,alpha,ah,read('saturated'),
        (ah<=.01)|(ah>=.99),read('endpoints'),read('degenerate'),bound,active,read('bf_energy'),dv,
        read('KL_in'),req,applied]
    assert len(fields)==len(METRICS)
    return np.stack(fields,-1).transpose(2,0,1,3).copy()

def decompose(err,readers,heads,kv_heads,lens):
    """Slot x reader x query head. Uniform over parents even with different CAL T."""
    assert err.shape==(sum(lens),len(readers),heads)and heads%kv_heads==0
    weights=np.repeat(1./np.asarray(lens),lens)
    args=[np.broadcast_to(v,err.shape).ravel()for v in (weights[:,None,None],
        np.array(readers,dtype=int)[None,:,None],(np.arange(heads)//(heads//kv_heads))[None,None,:])]
    stat=bias_parts(err.ravel(),*args)
    names=('global_bias_sq','between_layer','between_kv_inside_layer','within_layer_kv')
    row={k:float(stat[k])for k in ('bias','mae','mse')}
    row.update(zip(names,stat['parts']))
    row.update({k+'_share':(stat['shares'][i] if stat['shares']is not None else None)for i,k in enumerate(names)})
    row['identity_error']=abs(sum(stat['parts'])-stat['mse'])
    return row

def digest_info(info):
    # No task outcomes, no question strings, no unbound data sources.
    rows=[dict(j=i['j'],turn=i['turn'],src=i['src'],history=i['history'],meta=i['meta'],npz=i['npz'])for i in info]
    return SIG(rows),SIG([[r['j'],r['turn'],r['src'],r['history']]for r in rows])
def folds_data(root,tag,codec,pl,cell,fit,lock,ids):
    pages=[]
    for j,h in enumerate(lock['cal']):
        p=G.read(root/('In'+tag)/f'i{j:02}.json',h)
        assert p['j']==j and p['src']==ids['cal'][j]['src']
        checked(p['history'])
        pages.append(p)
    rd=sorted(sum(pl['readers'],[]))
    grid,kv,g=validate(pages,rd,codec,pl)
    means=[float(np.mean([np.mean(y-x)for x,y in page.values()]))for page in grid]
    np.testing.assert_allclose(means,fit['avg_delta'],atol=1e-10,rtol=0)
    for d in range(-1,12):
        fold=fit['all']if d<0 else fit['loo'][d]
        val=float(np.float32(-np.mean([means[i]for i in range(12)if i!=d])))
        assert val==fold['AVG1'] or abs(val-fold['AVG1'])<1.e-11
    return pages,grid

def bank_selected(root,j,cell):
    # Only the metadata whitelist. Neither execution generations nor labels are opened.
    data=G.read(root/f'i{j:02}.json')
    records=data['archive'][cell]['files']
    arch={n:{r:(checked(v['sha']),int(v['bytes']))for r,v in units.items()}for n,units in records.items()}
    binds=data['geometry'][cell]
    history=list(map(checked,data['hashes']))
    assert len(binds)==len(history)==2
    return arch,binds,history

def load(pl,cell,fit,pages,grid,ids,dev,checks,out,seen):
    tag,codec=cell.split('_')
    cal=ROOT/('Geo'+cell)
    bank=ROOT/BANK[tag]
    meta=[];packets={};cal_out={};by_mode={'DEV':[]}if dev else {'CAL_LOO':[],'CAL_FIT':[]}
    expected=None
    if dev:
        summ=G.read(ROOT/('Sum'+cell)/'summary.json')
        assert summ['cell']==cell and not summ['CAL_only'] and len(summ['inputs'])==108
        expected={(i['j'],i['turn']):(i['sha'],i['npz_sha'])for i in summ['inputs']if i['subset']!='CAL12'}
        assert len(expected)==96
    for iscal,j,t,path,blob,a,src,links in G.episodes(cal,bank/'geometry'/cell,cell,pl,fit,ids,cal_only=not dev):
        if iscal and dev:continue
        sh=G.digest(path);bh=checked(a['sha']);assert bh==G.digest(blob)
        if iscal:
            assert a['T']==pages[j]['T']and a['src']==pages[j]['src']
            history=pages[j]['history']
        else:
            if t==0:
                packets[j],bind,hist=bank_selected(bank,j,cell)
                assert all(set(packets[j][n])==set(rules)for n,rules in pl['reads'].items())
                for n,rs in pl['reads'].items():
                    x,size=packets[j][n]['0']
                    for name in rs:
                        y,actual=packets[j][n][name]
                        assert size==actual and actual>0
                        if name not in ('IP','IP1'):assert x==y
                        out.put('geomv2_archives.csv.gz',dict(cell=cell,j=j,parent=ids['dev'][j]['parent'],
                            layout=n,rule=name,archive_sha=y,raw_archive_sha=x,archive_bytes=actual,same_as_raw=int(y==x)))
            history=hist[t]
            assert (sh,bh)==(bind[t]['meta'],bind[t]['detail'])==expected[j,t]
            assert bind[t]['path']==path.stem
            checked(a['teacher_first'])
        evidence=dict(cell=cell,subset='CAL12'if iscal else ids['dev'][j]['group'],j=j,turn=t,
            src=a['src'],history=history,teacher=pages[j]['verify']['sha']if iscal else a['teacher_first'],teacher_archive=a['teacher']if iscal else None,
            N=a['N'],T=a['T'],s=a['s'],rope_delta=a['rope_delta'],heads=a['heads'],kv_heads=a['kv_heads'],
            meta=sh,npz=bh,atoms=len(src),mapping_sha=SIG([a['sources'],a['idx']]))
        # Same teacher history, positions, reader/head support and BF statistics across encoders.
        with np.load(blob,allow_pickle=False)as z:
            assert z.files==['a']
            raw=z['a']
        ix=links['12','0']
        key=(tag,iscal,j,t)
        bf=raw[ix][...,[a['keys'].index(k)for k in ('alpha','ell','bf_energy')]]
        support=tuple(evidence[k]for k in ('history','teacher','N','T','s','rope_delta','heads','kv_heads'))+(
            tuple(tuple(src[i][:2])for i in ix),hashlib.sha256(bf.tobytes()).hexdigest())
        if key in seen:assert seen[key]==support,(key,'teacher mismatch across codecs')
        else:seen[key]=support
        evidence['teacher_support']=SIG(support);meta.append(evidence)
        out.put('geomv2_inputs.csv',evidence)
        for label in by_mode:
            val=recover(a,raw,src,links,fit,j,label,checks,grid if iscal else None)
            if label!='CAL_FIT':
                obs=val[...,POS['E_read']].mean((0,2))
                for (n,m),atoms in links.items():
                    record(checks,'layout_E',obs[atoms].mean(),a['risk'][n][m]['E'])
            by_mode[label].append(val)
    assert len(meta)==(96 if dev else 12)
    return src,links,meta,packets,{n:np.concatenate(v)for n,v in by_mode.items()}


def lookup(pl,layout,rule,idx,src):
    groups={owner:g for g,owners in enumerate(pl['groups'])for owner in owners}
    specs=[src[k]for k in idx];readers=[s[0]for s in specs]
    assert len(set(readers))==len(readers)==sum(map(len,pl['readers']))
    record_groups=[groups[s[1]]for s in specs]
    spec_hash=SIG([[k,*src[k]]for k in idx])
    k1=[s for s in specs if s[2]==1]
    return dict(layout_sha=pl['cert'][layout]['sha'],atom_sha=spec_hash,
        atoms=ENC(idx),read_layers=ENC(readers),owners=ENC([s[1]for s in specs]),groups=ENC(record_groups),
        readers=len(idx),K1_readers=len(k1),K1_owners=len({s[1]for s in k1}),
        K1_groups=ENC(sorted({groups[s[1]]for s in k1})),
        K1_exposure=len(k1)/len(idx),K1_is_total=int(len(k1)==len(idx)),
        K1_is_zero=int(not k1),nominal_bits=pl['cert'][layout]['net'])

def summarize(pl,cell,lock,src,links,meta,packets,by_mode,ids,checks,nested,out):
    tag,codec=cell.split('_')
    subsets={'DEV':('DEV','DEV2','DEV1'),'CAL_LOO':('CAL_LOO',),'CAL_FIT':('CAL_FIT',)}
    overview={};H=meta[0]['heads'];K=meta[0]['kv_heads']
    for (layout,rule),ix in links.items():
        for k in ix:
            r,s,b,v,m,h=src[k]
            gp=next(g for g,owners in enumerate(pl['groups'])if s in owners)
            out.put('geomv2_atoms.csv',dict(cell=cell,split='DEV'if packets else 'CAL',layout=layout,rule=rule,
                 atom=k,layer=r,owner=s,source_group=gp,k_bit=b,v_bit=v,decoder=m,shift=h,heads=H,kv_heads=K,gqa=H//K))
    for mode in ('CAL_FIT','CAL_LOO','DEV'):
        if mode not in by_mode:continue
        for subset in subsets[mode]:
            dev=mode=='DEV'
            z=by_mode[mode]
            sub=meta
            if subset=='DEV2':z=z[:48];sub=meta[:48]
            elif subset=='DEV1':z=z[48:];sub=meta[48:]
            jids=sorted({m['j']for m in sub})
            n=len(jids)
            lens=[sum(m['T']for m in sub if m['j']==j)for j in jids]
            if dev:assert lens==[2]*n and n==(48 if subset=='DEV'else 24)
            else:assert n==12 and max(lens)<=4
            assert len(z)==sum(lens)
            begin=np.r_[0,np.cumsum(lens)[:-1]]
            div=np.asarray(lens)[:,None]
            geom_hash,hist_hash=digest_info(sub)
            # Comparing all layouts uses only configured reader atoms; H slots
            # in each KV group are contiguous, and each parent has mass 1/n.
            page_by_atom=np.add.reduceat(z.mean(2),begin,axis=0)/div[:,:,None]
            assert page_by_atom.shape==(n,len(src),len(METRICS))
            rank={'12':0,'21':1}
            order=sorted(links,key=lambda pair:(rank.get(pair[0],2),pair[0]))
            for layout,rule in order:
                idx=links[layout,rule]
                scope=lookup(pl,layout,rule,idx,src)
                archive_hash=raw_hash=None;same=None;min_b=max_b=None
                if dev:
                    arch=[packets[j][layout][rule]for j in jids]
                    ref=[packets[j][layout]['0']for j in jids]
                    archive_hash=SIG([[j,*p]for j,p in zip(jids,arch)])
                    raw_hash=SIG([[j,*p]for j,p in zip(jids,ref)])
                    same=sum(v==w for v,w in zip(arch,ref))
                    min_b=min(v[1]for v in arch);max_b=max(v[1]for v in arch)
                    assert (same==n or rule in ('IP','IP1'))
                def by_rule(r):
                    return page_by_atom[:,links[layout,r],:].mean(1)
                has_c=(layout,'C')in links
                assert has_c or layout.startswith('Jrot')
                page=by_rule(rule);raw=by_rule('0');cal=by_rule('C')if has_c else raw
                E=page[:,POS['E_read']];E0=raw[:,POS['E_read']];EC=cal[:,POS['E_read']]
                star=page[:,POS['E_star']]
                record(checks,'fixed_decode_star',cal[:,POS['E_star']],raw[:,POS['E_star']])
                if not scope['K1_readers']:record(checks,'no_K1_control',raw,cal)
                if rule in ('C','-C','AVG1','ZERO'):
                    record(checks,'same_content',star,raw[:,POS['E_star']])
                if mode=='CAL_FIT' and layout=='12' and rule=='C':
                    record(checks,'in_sample_vs_nested',page[:,POS['partition_kl_nat']].mean(),nested['layer_kv']['cal_fit_kl_bf16'])
                if mode=='CAL_LOO' and layout=='12' and rule=='C':
                    record(checks,'loo_vs_nested',page[:,POS['partition_kl_nat']].mean(),nested['layer_kv']['cal_loo_kl_bf16'])
                m=dict(zip(METRICS,page.mean(0)))
                active=m['K1_active']
                record(checks,'K1_exposure',active,scope['K1_exposure'])
                boundary=m['C_boundary_on_K1_contribution']/active if active>0 else None
                common=dict(cell=cell,model=tag,codec=codec,layout=layout,rule=rule,subset=subset,
                    pages=n,slots=len(z),points=len(z)*H*len(idx),heads=H,kv_heads=K,
                    cells_equal_weight='page>effective_reader>query_head>valid_position',
                    history_kind='BF_teacher_two_first_positions'if dev else'BF_teacher_1_to_4',
                    calibration='11_of_12'if mode=='CAL_LOO'else'12_of_12',
                    geometry_sha=geom_hash,history_sha=hist_hash,archive_sha=archive_hash,raw_archive_sha=raw_hash,
                    equal_archive_pages=same,bytes_min=min_b,bytes_max=max_b,
                    table_sha=lock['table'],plan_sha=lock['plan'],missing_C_reason=''if has_c else 'Jrot: C absent from original matrix',**scope)
                add=dict(E0=E0,EC=EC,E_read_minus_E0=E-E0,E_read_minus_E_star=E-star,
                    E_C_minus_E0=EC-E0,E_C_minus_E_star=EC-cal[:,POS['E_star']],
                    E_star_C=cal[:,POS['E_star']],
                    mae_minus_raw_pp=page[:,POS['mae_pp']]-raw[:,POS['mae_pp']],
                    kl_minus_raw_nat=page[:,POS['partition_kl_nat']]-raw[:,POS['partition_kl_nat']])
                if not has_c:
                    for k in ('EC','E_C_minus_E0','E_C_minus_E_star','E_star_C'):add[k]=None
                if (layout,'AVG1')in links:
                    avg=by_rule('AVG1')
                    pairs=dict(C_minus_AVG1_mae_pp=cal[:,POS['mae_pp']]-avg[:,POS['mae_pp']],
                       C_minus_AVG1_kl_nat=cal[:,POS['partition_kl_nat']]-avg[:,POS['partition_kl_nat']],
                       C_minus_AVG1_E=EC-avg[:,POS['E_read']])
                else:pairs={k:None for k in ('C_minus_AVG1_mae_pp','C_minus_AVG1_kl_nat','C_minus_AVG1_E')}
                row={**common,**m,**{k:v.mean()if v is not None else None for k,v in add.items()},
                    **{k:v.mean()if v is not None else None for k,v in pairs.items()},
                    'C_boundary_on_K1':boundary,
                    'star_over_EC':float(cal[:,POS['E_star']].mean()/EC.mean())if has_c and EC.mean()>1.e-12 else None}
                for name in ('bias_pp','mae_pp','partition_kl_nat','E_read','E_star','E_read_minus_E0','E_read_minus_E_star',
                             'E_C_minus_E0','E_C_minus_E_star','delta_vis','teacher_saturated','read_saturated','projection_boundary'):
                    p=add[name]if name in add else page[:,POS[name]]
                    qs=np.quantile(p,[.05,.5,.95])if p is not None else [None]*3
                    for lab,val in zip(('05','50','95'),qs):row[name+'_page'+lab]=val
                if rule in ('0','C','AVG1'):
                    e=z[...,POS['bias_pp']][:,idx,:]/100.
                    parts=decompose(e,[src[k][0]for k in idx],H,K,lens)
                    record(checks,'bias',100*parts['bias'],m['bias_pp'],1e-9)
                    record(checks,'mae',100*parts['mae'],m['mae_pp'],1e-9)
                    out.put('bias_components.csv',dict(**common,**parts))
                out.put('geometry_only.csv',row)
                if subset in ('CAL_LOO','CAL_FIT','DEV'):
                    for k,j in enumerate(jids):
                        who=ids['dev'if dev else'cal'][j]
                        out.put('geomv2_pages.csv.gz',dict(cell=cell,layout=layout,rule=rule,subset=subset,
                            batch=who['group']if dev else'CAL12',j=j,parent=who['parent'],
                            archive_sha=packets[j][layout][rule][0]if dev else None,
                            drop=j if subset=='CAL_LOO'else -1,positions=lens[k],
                            **dict(zip(METRICS,page[k])),**{key:val[k]if val is not None else None for key,val in add.items()},
                            **{key:val[k]if val is not None else None for key,val in pairs.items()}))
                if tag=='Q'and rule=='C':
                    orig,adj=raw[:,POS['bias_pp']].mean(),cal[:,POS['bias_pp']].mean()
                    target=(-10.32,.84)if codec=='rot'else(47.15,3.27)
                    hit=tuple(round(float(v),2)for v in (orig,adj))==target
                    if layout=='12'or hit:overview[subset+'/'+layout]=dict(raw=orig,C=adj,match=hit)
            print(cell,subset,n,len(links),flush=True)
    return overview

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('cal','full'))
    p.add_argument('--out',required=True)
    p.add_argument('--cell',choices=CELLS)
    p.add_argument('--verdict-sha')
    p.add_argument('--reuse-cal')
    args=p.parse_args()
    if args.phase=='full':
        checked(args.verdict_sha)
        assert not args.cell,'full run includes all eight cells'
    else:assert not args.verdict_sha and not args.reuse_cal
    t0=time.monotonic();utc=stamp()
    cells=[args.cell]if args.cell else list(CELLS)
    paths=sources()
    ids=G.read(ROOT.parents[1]/'R10/allow10.json',G.ALLOW)
    assert len(ids['dev'])==48 and len(ids['cal'])==12 and len({x['parent']for x in ids['dev']+ids['cal']})==60
    locks=G.read(ROOT/'layouts.lock.json')['cells']
    dest=bind(args.out);dest.mkdir()
    out=Sink(dest)
    checks={};data={};summary={};seen={};support={}
    if args.reuse_cal:
        src=bind(args.reuse_cal)
        receipt=G.read(src/'geomv2_receipt.json')
        assert receipt['phase']=='cal'and receipt['cells']==cells and paths==receipt['inputs'] and receipt['allow']==G.ALLOW
        out.reuse(src,receipt['files']);checks=receipt['checks'];data=receipt['nested'];summary=receipt['q_examples']
        support=receipt['support']
    for cell in cells:
        t=time.monotonic()
        tag,codec=cell.split('_');lock=locks[cell];folder=ROOT/'layouts'/cell
        pl=G.read(folder/'plan.json',lock['plan'])
        fit=G.read(folder/'calibration.json',lock['table'])
        assert pl['tag']==tag and pl['codec']==codec and pl['unit']==cell
        pages,grid=folds_data(ROOT,tag,codec,pl,cell,fit,lock,ids)
        if not args.reuse_cal:
            data[cell]=fit_nested(cell,grid,fit,out)
            checks[cell]={};summary[cell]={};support[cell]={}
        modes=[False]if not args.reuse_cal else []
        if args.phase=='full':modes.append(True)
        for dev in modes:
            a=load(pl,cell,fit,pages,grid,ids,dev,checks[cell],out,seen)
            support[cell]['DEV'if dev else'CAL']=digest_info(a[2])[0]
            summary[cell].update(summarize(pl,cell,lock,*a,ids,checks[cell],data[cell],out))
            del a
        print(cell,round(time.monotonic()-t,3),'sec',checks[cell],summary[cell],flush=True)
    details=out.digest()
    record=dict(phase=args.phase,cells=cells,created=utc,finished=stamp(),elapsed=time.monotonic()-t0,
        verdict_sha_supplied_by_original_workflow=args.verdict_sha,allow=G.ALLOW,inputs=paths,files=details,
        cal_reused=G.digest(bind(args.reuse_cal)/'geomv2_receipt.json')if args.reuse_cal else None,
        checks=checks,nested=data,q_examples=summary,support=support,
        numpy=np.__version__,python=sys.version,
        scope='Descriptive only. No generations, labels or utility data. No new forwards. No selection on DEV.',
        weights='Uniform pages. Within page: uniform effective read layers, query heads and valid positions including both fixed teacher turns for DEV.',
        units='Signed and absolute probability in percentage points. Bernoulli KL in nats. bias_components.csv in probabilities and probability squared. Raw E in original unnormalized units.',
        source='Actual BF16 offsets. Rebuilt CAL_FIT via distance polarization and checked against CAL_LOO. IP or CONST methods have their own conditional content and floor.')
    payload=json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.item())
    with (dest/'geomv2_receipt.json').open('x',encoding='utf8')as f:f.write(payload)
    print('completed',dest,round(record['elapsed'],2),flush=True)
if __name__=='__main__':main()

