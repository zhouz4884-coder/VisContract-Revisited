"""R10 B5 CPU audit. No auto-discovery or built-in evaluator.
run(folder125, folder150, old, score_id, out=None); score_id(qid,text) in [0,1].
Results are tables as lists of dicts, plus 'summary'. Only the caller can supply the scorer.
"""
from pathlib import Path
import ast,csv,hashlib,json,math,os,stat
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np

ROOT=Path(__file__).resolve().parent
SEED=6122811
SAMPLES=50000
CODES=('00','10','01','11')
NAMES=tuple(k+z for k in ('cache','sdpa','dense','split','shift') for z in (CODES if k in ('split','shift') else ('00','11')))
COMPS=tuple((a+x,b+x) for x in ('00','11')for a,b in [('sdpa','cache'),('sdpa','dense'),('sdpa','split'),('sdpa','shift'),('dense','split'),('dense','shift')])+tuple(('split'+x,'shift'+x)for x in CODES)
def require(ok,msg):
    if not ok:raise ValueError(msg)
def objhash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def _guard(path,mode='file'):
    p=Path(path)
    require('..'not in p.parts,'no traversal')
    p=p if p.is_absolute() else ROOT/p
    require(p!=ROOT and ROOT in p.parents,'only explicit R10 subpaths')
    for q in list(p.parents)[::-1]+[p]:
        if q!=ROOT and ROOT not in q.parents:continue
        if mode=='new' and q==p:
            require(not os.path.lexists(p),'new output directory required')
            continue
        st=q.lstat()
        require(not stat.S_ISLNK(st.st_mode)and not getattr(st,'st_file_attributes',0)&1024,'reparse point')
        require(stat.S_ISREG(st.st_mode) if q==p and mode=='file' else stat.S_ISDIR(st.st_mode),'bad kind')
    require(p.resolve(strict=mode!='new')==p,'not direct')
    return p
def _sha(p):return hashlib.sha256(_guard(p).read_bytes()).hexdigest()
def _read(p):return json.loads(_guard(p).read_bytes())
def _hex(v):
    return isinstance(v,str) and len(v)==64 and all(x in '0123456789abcdef'for x in v)
def _score(cb,k,y):
    s=cb(k,y['text'])
    require(not isinstance(s,bool) and math.isfinite(s) and 0<=s<=1,'score_id requires [0,1]')
    return float(s)*100
def _diff(a,b):
    common=0
    for i,j in zip(a['ids'],b['ids']):
        if i!=j:break
        common+=1
    return -1 if a['ids']==b['ids'] and a['eos']==b['eos'] else common
def _check_y(y):
    require(isinstance(y['text'],str)and isinstance(y['eos'],bool) and all(type(i)is int and i>=0 for i in y['ids']),'answer shape')
    require(len(y['ids'])<24 if y['eos'] else len(y['ids'])==24,'generation length')
def _header(stat0,layout,s,N,mode,cap):
    require(len(layout)==28 and sum(map(sum,layout))==cap,'bad net charge')
    require(stat0['layout']==layout and stat0['mode']==mode and stat0['cap']==cap,'wrong archive layout')
    require(_hex(stat0['sha']),'bad archive SHA')
    fee=[4*4*128*s+sum(4*(2*128+2*N+N*128*b//8) for b in kv)for kv in layout]
    require(stat0['header']==704 and stat0['by_source']==fee,'header or source charge mismatch')
    require(stat0['bytes']==704+sum(fee),'bad archive bytes')
    return stat0['bytes']
def _check_plan(e,rate):
    meta=e['meta'];v=e['layouts'];a='CF_LS';b='Q_swap'if rate==1.25 else 'K2V1'
    require(meta['tag']=='Q' and meta['codec']=='rot' and meta['rate']==rate and set(v)=={a,b},'Qwen layout set')
    for x in v.values():require(len(x)==28 and all(len(u)==2 and all(type(y)is int and 1<=y<=5 for y in u) for u in x) and sum(map(sum,x))==int(rate*56),'illegal layout')
    if rate==1.5:require(v[b]==[[2,1]]*28,'wrong K2/V1')
    else:
        target=next(((i,j,r)for i,p in enumerate(v[a])if p[0]==1 for j in range(27,-1,-1)
                     if i!=j for r in (1,0)if v[a][j][r]>1),None)
        require(target is not None,'no legal swap')
        i,j,r=target;copy=[list(y)for y in v[a]]
        copy[i][0]+=1;copy[j][r]-=1
        require(copy==v[b],'noncanonical swap')
    return a,b
def _old_sources():
    tr=ast.parse(_guard('qq10_regress.py').read_text(encoding='utf8'))
    d={n.targets[0].id:ast.literal_eval(n.value) for n in tr.body if isinstance(n,ast.Assign)
       and isinstance(n.targets[0],ast.Name)and n.targets[0].id in ('OLD','BYTES')}
    require(len(d['OLD'])==len(d['BYTES'])==8,'old bindings')
    return d
def _identity(w,x,old=False):
    require(w['src']==x['src'] and x['qids']==w['qids']and w['j']==x['j'] and w['i']==x['index' if old else 'i'],'wrong whitelist item')
    if not old:require(x['group']==w['group'],'group mismatch')
    return dict(j=w['j'],i=w['i'],group=w['group'],src=w['src'],parent=w['parent'])
def _segments(folders,W,rate=None):
    old=rate is None
    files=folders if isinstance(folders,(list,tuple))else[folders]
    require(bool(files),'no result folder')
    n=8 if old else 48
    limits=[];rows={};hashes={};provenance=None
    for sub in files:
        root=_guard(sub,'dir');f=root/'env.json';e=_read(f)
        require(e['allow']==_sha('allow10.json') and e['lock']==_sha('protocol.lock.json')and e['tag']=='Q','protocol mismatch')
        require(e['adapter']==_sha('qq10.py'),'adapter changed')
        require(e['env']['prior']['owner']==list(range(28)) and e['env']['prior']['price']==[2048]*28,'bad source mapping')
        require(e['env']['prior']['sources']['global']==list(range(28)) and e['env']['marker']>0,'bad global map')
        require(e['driver']==_sha('qq10_check.py' if old else 'qq10_8.py'),'driver changed')
        if old:
            require(e['mode']=='old'and e['regression']==_sha('qq10_regress.py'),'old driver mismatch')
        else:
            _check_plan(e,rate)
            require(set(e['branches'])==set(NAMES)and len(e['branches'])==14,'branches changed')
            require(all(_hex(e[k])for k in ('pool','local','codec','base','dp')),'missing inputs')
        identity={k:e.get(k)for k in ('env','pool','local','codec','dp','layouts','adapter','driver','base','qcheck','lock','allow')}
        if provenance is None:provenance=identity
        else:require(identity==provenance,'segment inputs or code changed')
        lo,hi=e['limits'];require(0<=lo<hi<=n,'segment bounds')
        limits.append([lo,hi]);hashes[str(f.relative_to(ROOT))]=_sha(f)
        for k in range(lo,hi):
            path=root/f'i{k-lo:04d}.json'
            require(k not in rows,'overlap between segments')
            x=_read(path)
            i=W['overlap'][k]if old else W['dev'][k]['i']
            j=next(w['j']for w in W['dev']if w['i']==i)
            _identity(W['dev'][j],x,old)
            rows[k]=(e,x)
            hashes[str(path.relative_to(ROOT))]=_sha(path)
    require(sorted(rows)==list(range(n)),'incomplete result, no denominator reduction')
    return [rows[j]for j in range(n)],dict(limits=limits,hashes=hashes,code=provenance)
def _old(w,x,e,cb,legacy):
    key=_identity(w,x,True);i=legacy['OLD'].index(w['i'])
    require(x['old_sha']==legacy['BYTES'][i] and x['codes_checked'] and _hex(x['concat_sha']),'old payload link')
    require(x['shape45']==e['batch45'] and x['delta']<=0,'old mRoPE or batch mismatch')
    # The actual cut is 15 fixed prefix tokens and N image rows for the eight frozen R9 records.
    N=x['cut']-15;require(N in range(1,3073) and x['cut']+x['delta']>15,'old geometry')
    for bits in (2,3):
        _header(x['envelope'][f'u{bits}{bits}'],[[bits,bits]]*28,15,N,'LS',56*bits)
    require(len(x['checks'])==2,'missing old turn')
    rows=[]
    for j,c in enumerate(x['checks']):
        require(c['turn']==j+1 and _hex(c['history']) and set(c['branches'])=={'full','u33','u22'},'missing old branch')
        for name,r in c['branches'].items():
            _check_y(r['result'])
            rec=dict(**key,turn=j+1,name=name,shape45=x['shape45'],N=N,delta=x['delta'],
                     old_seq=r['sequence'],old_text=r['text'],top_same=r['top_matches'],reference_history=c['history'],
                     first_divergence=None if r['sequence']else r['common_tokens'],native_old=c['native_vs_old']['sequence'],
                     tokens=len(r['result']['ids']),score_common=_score(cb,w['qids'][j],r['result']),hash=r['logits_sha'],
                     b45_old=r['b45']['sequence']if x['shape45']else None,
                     b45_solo=r['batch_solo']['sequence']if x['shape45']else None,
                     b45_kl_delta=r.get('b45_kl_delta'),b45_max_solo=r.get('b45_max_solo'),
                     native_kl=r.get('kl_native'),native_max=r.get('max_abs'),native_match=r.get('native_match',{}).get('sequence'))
            rows.append(rec)
    return rows

def _audit(v):
    if not v or not v.get('comparisons',0):return None
    require(v['comparisons']>0 and v['violations']>=0 and math.isfinite(v['max_abs']),'local audit')
    return bool(v['finite'] and v['violations']==0)
def _assert_turn(row,teacher,t,profile):
    y=row['y'];_check_y(y)
    require(row['common_sha']==teacher['history_sha'] and _hex(row['history_sha'])and _hex(row['first_sha']),'history or logit digest')
    require(math.isfinite(row['common_kl']) and row['common_kl']>=-1.e-7,'invalid KL')
    require(row['same_history']==(row['history_sha']==row['common_sha']),'history equality flag')
    require(t==1 or row['same_history'],'different question 1')
    require(row['suffix']>0 and row['common_len']>0 and
            (not row['same_history'] or row['suffix']==row['common_len']),'suffix metadata')
    require(len(row['trajectory'])==len(y['ids'])+int(y['eos']),'step count')
    for k,(tok,other,margin)in enumerate(row['trajectory']):
        require(margin>=0 and math.isfinite(margin),'invalid margin')
        if k<len(y['ids']) and margin>0:require(tok==y['ids'][k],'top1 mismatch')
    if row['top']['gap']>0:require(row['top']['top'][0]==row['trajectory'][0][0],'first step mismatch')
    if profile:require(_audit(row['audit']) is not None,'missing required local reassembly audit')
def _pairtrace(left,right,turns_l,turns_r,checks,score_l,score_r):
    for t,(a,b)in enumerate(zip(turns_l,turns_r,strict=True)):
        f=_diff(a['y'],b['y']);same=a['history_sha']==b['history_sha']
        x=checks[t]if checks else None
        if x:
            require(x['turn']==t+1 and x['same_history']==same and x['match']==(a['y']==b['y']) and x['first_difference']==f,'comparison row mismatch')
            require((same and math.isfinite(x['first_max_abs']))or (not same and x['first_max_abs']is None),'logit visibility')
        def margin(y):
            return y['trajectory'][f][2]if same and 0<=f<len(y['trajectory'])else None
        yield dict(pair=left+'_'+right,turn=t+1,sequence=f<0,text=a['y']['text']==b['y']['text'],
                   same_history=same,first_difference=f,first_logits_equal=(a['first_sha']==b['first_sha'])if same else None,
                   first_max_abs=x['first_max_abs']if x else None,first_margin_left=a['top']['gap'],
                   first_margin_right=b['top']['gap'],at_diverge_left=margin(a),at_diverge_right=margin(b),
                   U_equal=score_l==score_r,U_left=score_l,U_right=score_r)
def _page(w,x,e,rate,cb):
    common=dict(**_identity(w,x),rate=rate);base,alt=_check_plan(e,rate)
    tags={n:objhash(v)for n,v in e['layouts'].items()};ids=set(tags.values())
    require(x['layout_ids']==tags and set(x['layout_cost'])==set(x['results'])==ids,'layout linkage')
    require(x['same_layout']==(len(ids)==1) and abs(x['net']-rate)<1.e-10,'layout action')
    N,s=x['N'],x['s']
    require(0<N<=3072 and s>0 and -N<x['delta']<=0 and len(x['teacher'])==2,'image geometry')
    profile=bool(e['all_controls'] or x['j']==e['limits'][0])
    ref=[];parents=[];pairs=[];audit=[];values={};records=[]
    for t,c in enumerate(x['teacher']):
        require(_hex(c['history_sha']),'teacher history')
        for k in ('native','hf_cache','replay'):_check_y(c[k])
        for branch,delta in [('native','delta_native'),('hf_cache','delta_hf')]:
            y=c[branch];u=c['replay'];require(c[delta]==_diff(u,y),'teacher first-difference metadata')
        ref.append(_score(cb,w['qids'][t],c['replay']))
        records.append(dict(**common,turn=t+1,teacher_first_sha=c['history_sha'],hf_seq=c['delta_hf']==-1,native_seq=c['delta_native']==-1,
                            hf_diff=c['delta_hf'],native_diff=c['delta_native'],hf_kl=c['kl_hf'],native_kl=c['kl_native'],
                            hf_max=c['max_hf'],native_max=c['max_native'],teacher_score=ref[-1]))
    for name in (base,alt):
        hid=tags[name];results=x['results'][hid];a=results['answers'];checks=results['checks']
        require(set(a)==set(NAMES)and len(x['layout_cost'][hid])==2,'branches')
        receipt=x['layout_cost'][hid]
        for cost,mode in zip(receipt,('LS','IP')):
            require(_header(cost,e['layouts'][name],s,N,mode,int(rate*56))==x['bytes'],'layout file size')
        label=dict(**common,name=name,layout=hid,alias=(name==alt and x['same_layout']))
        points={}
        local_checks=[]
        for path in NAMES:
            rows=a[path];require(len(rows)==2,'missing turn')
            for t,u in enumerate(rows):
                explicit=path.startswith(('split','shift','dense'))
                _assert_turn(u,x['teacher'][t],t,profile and explicit)
                if explicit and _audit(u['audit']) is not None:local_checks.append(u['audit'])
                if t==1 and a[path][0]['y']['text']==x['teacher'][0]['replay']['text']:
                    require(u['same_history'],'identical answer generated different template')
            first,own=[_score(cb,w['qids'][t],u['y']) for t,u in enumerate(rows)]
            U=min(first,own);points[path]=U
            z=dict(**label,branch=path,N=N,s=s,delta=x['delta'],bytes=x['bytes'],sha_ls=receipt[0]['sha'],sha_ip=receipt[1]['sha'],
                   first=first,own=own,U=U,both=100*int(first==own==100),full_U=min(ref),common_kl=np.mean([y['common_kl']for y in rows]).item(),
                   first_kl=rows[0]['common_kl'],second_fixed_kl=rows[1]['common_kl'],same_history=rows[1]['same_history'],
                   n1=len(rows[0]['y']['ids']),n2=len(rows[1]['y']['ids']),cut1=not rows[0]['y']['eos'],cut2=not rows[1]['y']['eos'],
                   first_suffix=rows[0]['suffix'],own_suffix=rows[1]['suffix'],common_suffix=rows[1]['common_len'],
                   resource_peak=x['resource']['peak'],page_seconds=x['resource']['seconds'])
            parents.append(z)
        values[name]=points
        for left,right in COMPS+tuple(('cache'+z,k+z)for z in ('00','11')for k in ('dense','split','shift')):
            key=left[:-2]+'_'+right
            if (left,right)in COMPS:require(key in checks and len(checks[key])==2,'missing comparison record')
            for cmp in _pairtrace(left,right,a[left],a[right],checks.get(key),points[left],points[right]):
                pairs.append(dict(**label,**cmp))
        sham=[]
        for op in ('sham_split','sham_shift'):
            if op not in checks:
                require(not profile,'missing same-material sham');continue
            test=checks[op]
            require(math.isfinite(test['max_abs']) and _audit(test['local'])is not None,'missing sham metric')
            sham.append(test)
        audit.append(dict(**label,profile=profile,audited=len(local_checks),local_tiles=sum(t['comparisons'] for t in local_checks),
                      local_pass=all(_audit(t) for t in local_checks)if local_checks else None,
                      max_local=max((u['max_abs']for u in local_checks),default=None),
                      bad_elements=sum(t['violations'] for t in local_checks),
                      sham_n=len(sham),sham_same=all(x['same']and _audit(x['local'])for x in sham) if sham else None,
                      sham_max=max((x['max_abs']for x in sham),default=None)))
    D={n:values[alt][n]-values[base][n] for n in NAMES}
    out=dict(**common,same_layout=x['same_layout'],alternative=alt)
    for k in ('cache','sdpa','dense','split','shift'):
        out[k+'_D00']=D[k+'00'];out[k+'_D11']=D[k+'11']
        out[k+'_I']=D[k+'00']-D[k+'11']
        if k in ('split','shift'):
            a,b,c,d=[D[k+u]for u in CODES]
            out.update({k+'_D10':b,k+'_D01':c,k+'_H':c-b,k+'_C_alpha':.5*(a-b+c-d),k+'_C_m':.5*(a-c+b-d),
                        k+'_nonadd':d-b-c+a,k+'_closer':abs(c-d)-abs(b-d),
                        k+'_minus_native':out[k+'_I']-out['cache_I']})
            require(abs(out[k+'_C_alpha']+out[k+'_C_m']-out[k+'_I'])<1e-8 and
                    abs(out[k+'_C_alpha']-out[k+'_C_m']-out[k+'_H'])<1e-8,'D-identity')
    if x['same_layout']:require(all(abs(x0)<=1e-10 for x0 in D.values()),'same layout must contribute zero')
    return parents,pairs,audit,records,out

def _mean(x):
    vals=list(x)
    return math.fsum(vals)/len(vals)if vals else None
def _sign(x):return 1 if x>1.e-10 else -1 if x< -1.e-10 else 0
def _by(rows,key):
    out=defaultdict(list)
    for v in rows:out[v[key]].append(v)
    return out
def _slices(rows):
    groups=_by(rows,'group')
    yield 'ALL',rows
    for name,items in sorted(groups.items(),key=lambda item:str(item[0])):yield name,items
def _intervals(rows,metrics,kind='contrast'):
    records=[]
    for tag,block in _slices(rows):
        n=len(block)
        require(n>1 and len(set(x['parent']for x in block))==n,'wrong bootstrap level')
        draws=np.random.default_rng(SEED).integers(n,size=(SAMPLES,n))
        cnt=np.zeros((SAMPLES,n),dtype=np.float64)
        np.add.at(cnt,(np.arange(SAMPLES)[:,None],draws),1.)
        cols=list(metrics);mat=np.array([[v[x]for x in cols]for v in block],float)
        require(np.isfinite(mat).all(),'nonfinite statistic')
        means=mat.mean(0);emp=(cnt@mat)/n;loo=(mat.sum(0)-mat)/(n-1)
        def push(label,theta,boot,jack,vec):
            lo,hi=np.quantile(boot,[.025,.975])
            r=dict(rate=block[0]['rate'],group=tag,kind=kind,metric=label,n=n,
                   estimate=float(theta),lo=float(lo),hi=float(hi),loo_min=float(min(jack)),loo_max=float(max(jack)),
                   n_positive=None,n_negative=None,n_tie=None)
            if vec is not None:
                r.update(n_positive=int((vec>1.e-10).sum()),n_negative=int((vec< -1.e-10).sum()),n_tie=int((abs(vec)<=1.e-10).sum()))
            records.append(r)
        for j,k in enumerate(cols):push(k,means[j],emp[:,j],loo[:,j],mat[:,j])
        if kind=='contrast':
            for path in ('split','shift'):
                a,b,c=[cols.index(path+'_D'+k)for k in ('01','10','11')]
                calc=lambda y:abs(y[...,a]-y[...,c])-abs(y[...,b]-y[...,c])
                push(path+'_closer_on_means',calc(means),calc(emp),calc(loo),None)
    return records
def _closure(rate,t):
    bucket=t['endpoints'];audit=t['audits'];con=t['contrasts']
    eq_dir={k:_sign(_mean(v['split_'+k]for v in con))==_sign(_mean(v['shift_'+k]for v in con)) for k in ('H','I','C_alpha','C_m')}
    rows=[]
    for name,aa in _by(audit,'name').items():
        for code in ('00','11'):
            def part(a,b):return [v for v in bucket if v['name']==name and v['pair']==a+code+'_'+b+code]
            result=dict(rate=rate,name=name,endpoint=code,alias=bool(aa[0]['alias']),
                audited_pages=sum(a['profile']for a in aa),checked_local=sum(a['audited']for a in aa),
                max_abs_local=max((a['max_local']for a in aa if a['max_local']is not None),default=None),
                bad_local=sum(a['bad_elements']for a in aa),sham_n=sum(a['sham_n']for a in aa),
                sham_max=max((a['sham_max']for a in aa if a['sham_max']is not None),default=None))
            quality=bool(result['audited_pages'] and result['checked_local'] and result['sham_n'] and all(
                a['local_pass']is not False and a['sham_same']is not False for a in aa))
            matches={}
            for a,b in [('cache','dense'),('cache','split'),('cache','shift'),('sdpa','cache'),('sdpa','dense'),
                        ('sdpa','split'),('sdpa','shift'),('dense','split'),('dense','shift'),('split','shift')]:
                p=part(a,b);label=a+'_'+b
                require(len(p)==2*len(con),'endpoint denominator')
                bad=[u for u in p if not(u['sequence'] and u['text'] and u['same_history'] and u['U_equal'])]
                matches[label]=not bad
                result[label+'_seq_diff']=sum(not u['sequence']for u in p)
                result[label+'_hist_diff']=sum(not u['same_history']for u in p)
                result[label+'_U_diff']=len({u['parent']for u in p if not u['U_equal']})
                result[label+'_max_abs']=max((u['first_max_abs']for u in p if u['first_max_abs'] is not None),default=None)
                result[label+'_first_bad_j']=bad[0]['j'] if bad else None
            matched=matches['dense_split']and matches['dense_shift']and matches['split_shift']
            native=matched and all(matches.values())
            result.update(n_pages=len(con),n_turns=len(con)*2,local_ok=quality,matched=matched,native=native,
                  sham_debug_over_1e4=bool(result['sham_max'] is not None and result['sham_max']>1e-4),
                  status='CLOSED_NATIVE' if quality and native else 'MATCHED_ONLY' if quality and matched else 'UNRESOLVED')
            rows.append(result)
    all_native=all(v['status']=='CLOSED_NATIVE'for v in rows)
    all_match=all(v['status']!='UNRESOLVED'for v in rows)
    same=all(v['same_layout']for v in con)
    require(same or not any(v['same_layout']for v in con),'layout changes by parent')
    status='UNRESOLVED'
    if same:status='STRUCTURAL_ZERO'
    elif all_match and eq_dir['H'] and eq_dir['I']:
        status='CLOSED_NATIVE'if all_native else 'MATCHED_ONLY'
    return rows,dict(rate=rate,status=status,same_layout=same,endpoint_all_native=all_native,
        explicit_all_closed=all_match,direction_matches=eq_dir,direction_present=any(_sign(_mean(
            v[k+'_H']for v in con))!=0 for k in ('split','shift')),n=len(con),
        fully_profiled=all(a['profile']for a in audit),
        sham_warning=any(v['sham_debug_over_1e4']for v in rows))
def _summary(t):
    roll=[]
    for name,r in _by(t['parents'],'name').items():
        for branch,seg in _by(r,'branch').items():
            for g,data in _slices(seg):
                summary={k:_mean(o[k]for o in data)for k in ('first','own','U','both','common_kl','first_kl','second_fixed_kl','bytes')}
                roll.append(dict(rate=data[0]['rate'],group=g,name=name,branch=branch,n=len(data),alias=data[0]['alias'],
                      own_history_changed=sum(not o['same_history']for o in data),cut1=sum(o['cut1']for o in data),
                      cut2=sum(o['cut2']for o in data),**summary))
    return roll
def _data12(W):
    require(len(W['dev'])==48 and len(W['overlap'])==8 and len(set(W['overlap']))==8,'whitelist counts')
    require(len({v['src']for v in W['dev']})==len({v['parent']for v in W['dev']})==48,'duplicate parent')
    require([w['j']for w in W['dev']]==list(range(48)) and sorted(Counter(w['group']for w in W['dev']).values())==[24,24],'split')
    require(len({q for v in W['dev']for q in v['qids']})==96,'duplicate questions')
def _compute(W,sets,cb,legacy):
    _data12(W)
    result={k:[]for k in ('old','old_summary','parents','endpoints','contrasts','audits','references','intervals','closure','averages')}
    require(legacy['OLD']==tuple(W['overlap']),'old sample ordering')
    for e,x in sets['old']:
        result['old'].extend(_old(W['dev'][x['j']],x,e,cb,legacy))
    require(len(result['old'])==48,'missing old pages')
    for name,v in _by(result['old'],'name').items():
        s=dict(name=name,turns=len(v),n_parents=len(set(x['parent']for x in v)))
        for key in ('old_seq','old_text','top_same','native_old','b45_old','b45_solo','native_match'):
            obs=[x[key]for x in v if x[key]is not None];s[key+'_n']=len(obs);s[key+'_match']=sum(obs)
        for key in ('native_kl','b45_kl_delta','native_max','b45_max_solo'):
            s[key+'_absmax']=max((abs(x[key])for x in v if x[key]is not None),default=None)
        s['U_common']=_mean(min(q['score_common']for q in y)for y in _by(v,'parent').values())
        result['old_summary'].append(s)
    status=[]
    for rate in (1.25,1.5):
        block={k:[]for k in ('parents','endpoints','audits','references','contrasts')}
        for j,(e,x)in enumerate(sets[rate]):
            require(j==x['j'],'whitelist order')
            a,s,l,r,ct=_page(W['dev'][j],x,e,rate,cb)
            block['parents']+=a;block['endpoints']+=s;block['audits']+=l;block['references']+=r;block['contrasts'].append(ct)
        require(len(block['contrasts'])==48,'missing DEV parent')
        for k,v in block.items():result[k]+=v
        fields=[k for k in block['contrasts'][0]if k not in ('j','i','src','parent','group','rate','alternative','same_layout')]
        result['intervals']+=_intervals(block['contrasts'],fields)
        closure,st=_closure(rate,block)
        st.update(native_greedy_diff=sum(not r['native_seq']for r in block['references']),
                  no_hook_full_diff=sum(not r['hf_seq']for r in block['references']),
                  turns=len(block['references']))
        result['closure']+=closure;status.append(st);result['averages']+=_summary(block)
    result['summary']=dict(seed=SEED,samples=SAMPLES,scope='Qwen only, paired descriptive 95% by parent',
        sign='D = fixed neighbor (or K2V1) minus CF_LS; I = D00 - D11; H = D01 - D10',
        native_branch='cache (HF native, no SDPA override)',sdpa_branch='SDPA prefix injection, separate row',
        checks=status,old=result['old_summary'],sample_count=48)
    return result
def run(folder125,folder150,old,score_id,out=None):
    """Pass named R10 directories (or lists of non-overlapping segments) and a 0..1 scorer.
    No score is requested until all explicit segments, whitelists, prices and record shapes are resolved.
    """
    from base10 import W
    _data12(W)
    require(callable(score_id),'scorer callback required')
    runs={};provenance={}
    for key,src in [('old',old),(1.25,folder125),(1.5,folder150)]:
        runs[key],provenance[str(key)]=_segments(src,W,None if key=='old'else key)
    valid={k for v in W['dev']for k in v['qids']}
    # Perform all receipt and answer shape checks before making the first scorer call.
    # The discarded pass computes no real scores and emits no table or closure status.
    legacy=_old_sources()
    require(legacy['OLD']==tuple(W['overlap']),'legacy whitelist changed')
    def validate_only(k,v):
        require(k in valid and isinstance(v,str),'invalid grading key or text')
        return 0.0
    for e,x in runs['old']:_old(W['dev'][x['j']],x,e,validate_only,legacy)
    for rate in (1.25,1.5):
        for j,(e,x) in enumerate(runs[rate]):_page(W['dev'][j],x,e,rate,validate_only)
    def checked(k,v):
        require(k in valid,'scoring refused for non-DEV question')
        return score_id(k,v)
    data=_compute(W,runs,checked,legacy)
    data['summary']['files']={k:dict(limits=h['limits'],hashes=h['hashes'])for k,h in provenance.items()}
    if out is not None:
        dest=_guard(out,'new');dest.mkdir()
        for name,rows in data.items():
            if name=='summary':continue
            cols=list(dict.fromkeys(k for r in rows for k in r))
            with (dest/(name+'.csv')).open('x',encoding='utf-8',newline='')as f:
                w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
        with (dest/'summary.json').open('x',encoding='utf8')as f:
            json.dump(data['summary'],f,indent=2,ensure_ascii=False,allow_nan=False)
    return data


