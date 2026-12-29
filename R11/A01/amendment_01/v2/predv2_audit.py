"""A01 v2: CAL-only lock and ranking audit, including all frozen controls.
A historical choice is separated from a deterministic derivation and a new probe.
No generated strings, label file, DEV archive or task score is an input.
"""
from pathlib import Path
from collections import Counter
import datetime,hashlib,json,sys,math,csv,time
import numpy as np
from predv2_export import V,A,CELLS,FIELDS,check,sha,get,utc,ids,write,linked
from choice_check import EPS,supplement
sys.path.insert(0,str(A))
import layout11 as L

LOCK='PRELOCKED'
DER='DERIVED_FROM_LOCK'
LATE='POSTHOC_EXPLORATORY'
NA='MISSING'
units=('A150','A22')
def canon(a):return hashlib.sha256(json.dumps(a,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()
def instant(s):return datetime.datetime.fromisoformat(s)
def equal(a,b,where):
    if a!=b:raise ValueError(where)
def close(a,b,where):
    if not np.allclose(a,b,rtol=1e-13,atol=1e-13):raise ValueError(where)
def mean(seq):return math.fsum(seq)/len(seq)
def low(x):return [i for i,z in enumerate(x) if z-min(x)<=EPS]
def chosen(x):return [1./len(low(x)) if i in low(x) else 0. for i in range(len(x))]
def flip(a,b):
    return [[i,j] for i,x in enumerate(a) for j,y in enumerate(a) if x-y>EPS and b[j]-b[i]>EPS]
def gap(x):
    a,b=sorted(x)[:2]
    return b-a
def get_inputs():
    inputs={}
    manifest=get(V/'received.json')['locks']
    for k,h in manifest.items():
        k=k.replace('\\','/')
        if k=='kit/R11_Goal.md':continue
        equal(sha(A/k),h,'lock '+k)
        inputs[k]=h
    for n in ('predv2_time.json','chronov2.json','choice_check.receipt.json','received.json',
              'predv2_export.py','predv2_mix.py','predv2_audit.py','predv2_cal.json','predv2_support.json','predv2_mix.lock.json'):
        inputs['amendment_01/v2/'+n]=sha(V/n)
    for n in ('layout11.py','cal11.py','read11.py','freeze11b.py','fit11.py','geom11.py','../../R10/exec10.py','../../R10/allow10.json'):
        inputs[n]=sha(A/n)
    p0=get(A/'protocol.lock.json')
    p=get(A/'protocol.r2.lock.json')
    expected=manifest['kit/R11_Goal.md']
    equal(p['rules'],expected,'frozen goal digest')
    equal(hashlib.sha256(p['goal'].encode()).hexdigest(),expected,'text of goal')
    equal(p['parent'],inputs['protocol.lock.json'],'r2 parent')
    equal(p['card'],inputs['decision_card.zh.md'],'card')
    equal(p['allow'],inputs['../../R10/allow10.json'],'allow')
    equal(inputs['../../R10/exec10.py'],p['deps']['exec10.py'],'full-vocabulary KL code')
    for f in ['cal11.py','layout11.py']:equal(inputs[f],p['frozen'][f],f)
    a,b,c=linked()
    equal(a['root'],p['parent'],'layouts root')
    check(a['version']==b['protocol']==c['protocol']==inputs['protocol.r2.lock.json'],'protocol ids')
    check(a['planner']==b['planner']==c['planner']==inputs['layout11.py'],'planner')
    equal(a['script'],inputs['fit11.py'],'fit')
    check(b['code']==c['code']==inputs['freeze11b.py'],'freezer')
    t=get(V/'predv2_time.json')
    chron=get(V/'chronov2.json',t['sha256'])
    equal(chron['sha'],manifest,'chronology anchors')
    stamps=[p0['utc'],p['revision_utc'],a['created'],b['locked'],c['locked'],t['first_dev_utc']]
    equal(stamps,[chron[k] for k in ('protocol','r2','layouts','local','full','first_dev_utc')],'timestamp anchors')
    ts=list(map(instant,stamps))
    check(all(a<b for a,b in zip(ts,ts[1:])),'predictions before earliest DEV job including smoke')
    stamp=dict(protocol=stamps[0],r2=stamps[1],layouts=stamps[2],F=stamps[3],D=stamps[4],first_dev_bound=stamps[5],
               margin_seconds=(ts[-1]-ts[-2]).total_seconds(),evidence=t)
    ch=get(V/'choice_check.receipt.json')
    check(ch['rc']==0 and ch['code']==sha(V/'choice_check.py'),'choice_check smoke')
    support=get(V/'predv2_support.json')
    mix=get(V/'predv2_mix.lock.json')
    clean=get(V/'predv2_cal.json')
    equal(set(clean),set(CELLS),'mix units')
    check(mix['used_for_verdict']==False and mix['script']==sha(V/'predv2_mix.py') and mix['choice']==ch['code'],'probe provenance')
    check(mix['input_sha256']==support['cal']==sha(V/'predv2_cal.json') and support['script']==sha(V/'predv2_export.py'),'whitelisted inputs')
    check(instant(mix['started_utc'])>=instant(support['created_utc']) and instant(mix['created_utc'])>=instant(mix['started_utc']),'probe timing')
    for k,h in support['inputs'].items():equal(h,inputs[k],k)
    return inputs,stamp,(a,b,c),support['detail'],clean,mix

def bf16(x):
    b=int(np.float32(x).view('uint32'))
    return float(np.uint32((b+0x7fff+((b>>16)&1))&0xffff0000).view('float32'))

def fit_check(tbl,raw,readers,g,folder):
    # Recompute page-equal Bernoulli KL derivative at every stored optimizer, including the 12 leave-outs.
    sig=lambda a:1./(1+np.exp(-np.array(a,dtype=np.float64)))
    table=np.fromfile(folder/'C.f32',dtype='<f4')
    equal(table.tolist(),[r['stored'] for r in tbl['all']['rows']],'deployment table')
    maxerr=0.; n=0
    for drop,fold in zip(range(-1,12),[tbl['all']]+tbl['loo']):
        equal(fold['drop'],drop,'drop')
        rec=fold['rows']
        equal([(z['layer'],z['kv']) for z in rec],[(r,j) for r in readers for j in range(g)],'fold order')
        for z in rec:
            k,j=str(z['layer']),z['kv']
            c=z['c']
            equal(float(np.float32(c)),z['stored'],'fp32 request')
            equal(bf16(z['stored']),z['applied'],'BF16 application')
            equal(fold['C'][k][j],z['stored'],'C crossfit')
            pages=[item[k] for i,item in enumerate(raw) if i!=drop]
            parts=[sig(np.array(u['raw'][j])+c)-sig(u['bf'][j]) for u in pages]
            equal(sum(map(len,parts)),z['n'],'teacher support count')
            grad=mean([float(np.mean(q)) for q in parts])
            err=max(0.,-grad) if c==-8 else max(0.,grad) if c==8 else abs(grad)
            check(-8<=c<=8 and err<1e-11 and abs(z['weight']-len(parts))<1e-10,'crossfit KKT')
            maxerr=max(maxerr,err); n+=1
    return dict(rows=n,max_kkt=maxerr)

def check_cell(cell,locks,support,clean):
    a,b,c=locks
    x,y,z=[l['cells'][cell] for l in locks]
    tag,codec=cell.split('_')
    folder=A/'layouts'/cell
    pl=get(folder/'plan.json',x['plan']); table=get(folder/'calibration.json',x['table'])
    equal(x['assets'],table['assets'],'asset table')
    for k,h in x['assets'].items():equal(sha(folder/(k+'.f32')),h,'asset')
    equal(pl['unit'],cell,'plan cell')
    geo=A/('Geo'+cell); full=A/('Full'+tag)/cell
    equal(b['jobs'][cell],geo.name,'Geo location')
    equal(c['jobs'][cell],full.relative_to(A).as_posix(),'Full location')
    ge=get(geo/'env.json')
    check(ge['cell']==cell and ge['lock']==b['layouts'] and ge['script']==sha(A/'geom11.py'),'geo script')
    env=get(full.parent/'env.json')
    check(env['argv'][0]=='read11.py' and env['local']==c['local'] and env['lock']==a['root'],'full command')
    proof=get(full/'result.json',z['result'])
    check(proof['cell']==cell and proof['local']==c['local'],'proof')
    check(instant(b['locked'])<=instant(proof['locked'])<=instant(c['locked']),'CAL chronology')
    allow=get(A/'../../R10/allow10.json')['cal']
    readers=sorted(r for rr in pl['readers'] for r in rr)
    check(len(set(readers))==len(readers),'duplicate reader')
    if clean['available']:
        equal(support['readers'],pl['readers'],'mix source groups')
        for k in FIELDS:
            equal([mean(x) for x in zip(*(r[k] for r in support['pages']))],clean[k],'mean by source '+k)
    gpages=[]; fp=[]; raw=[]; hashes=[]
    for i in range(12):
        name=f'i{i:02d}.json'
        prep=get(A/('In'+tag)/name,x['cal'][i])
        g=get(geo/name,y['source'][name]); f=get(full/name)
        hashes.append(sha(full/name))
        v=prep['verify']; t=prep['T']
        check(g['src']==prep['src']==f['src']==allow[i]['src'] and g['j']==prep['j']==i and g['turn']==0,'CAL identity')
        check(prep['history']==f['history'] and g['T']==t==f['T']==v['T'] and t>0 and v['maxerror']==0,'teacher chronology')
        check(g['model']==tag and g['codec']==codec and g['N']==prep['N'] and g['s']==prep['s'],'model and mask')
        equal(list(map(int,prep[codec])),readers,'reader coverage')
        for r in readers:
            meta=prep[codec][str(r)]
            check(meta['s']==pl['owner'][r] and meta['T']==t and meta['G']*g['kv_heads']==g['heads'],'readout group')
            for col in ('bf','raw'): equal(np.shape(meta[col]),(g['kv_heads'],meta['G']*t),'query word alignment')
        if clean['available']:
            s=support['pages'][i]
            check(s['fold']==i and s['atom_sha256']==g['sha'],'NPZ proof')
            equal(s['n'],[len(u)*t*g['heads'] for u in pl['readers']],'group support')
        equal(g['denom'],y['energy'][i],'energy')
        equal(sum(k['n'] for k in f['calls']),len(f['order']),'calibration batch sizing')
        check(len(set(map(tuple,f['order'])))==len(f['order']) and f['width']==10,'batch layout count')
        for panel in units:
            sc=pl['panels'][panel]
            low_size=set()
            for arm in [sc['H']]+sc['K']+sc['V']:
                layout=pl['layouts'][arm]
                sig=pl['cert'][arm]['sha']
                equal(canon(layout),sig,'layout digest')
                metadata=f['inputs'][sig]
                check(metadata['layout']==layout and metadata['mode']=='LS' and metadata['cap']==pl['cert'][arm]['cap'],'D archive layout')
                check(sum(metadata['by_source'])+metadata['header']==metadata['bytes'],'D physical path')
                if arm!=sc['H']:low_size.add(metadata['bytes'])
                if arm not in sc['K']+[sc['H']]:continue
                for rule in ('0','C'):
                    requested=rule if pl['cert'][arm]['global_K1'] else '0'
                    check([sig,requested] in f['order'],'D whole layout executed')
                    kl=f['raw'][arm][rule]
                    check(len(kl)==t and min(kl)>-1e-9 and all(map(math.isfinite,kl)),'KL per valid word')
                    close(float(np.mean(kl)),proof['kl'][arm][rule][i],'D word aggregation')
                    equal(proof['kl'][arm][rule][i],z['cal_inputs'][arm][rule][i],'D lock input')
                    for metric,series in y['cal_inputs'][arm][rule].items():
                        equal(g['risk'][arm][rule][metric],series[i],'F lock input '+metric)
            equal(len(low_size),1,'bytes of complete low menu')
        gpages.append(g);fp.append(f);raw.append(prep[codec])
    fc=fit_check(table,raw,readers,gpages[0]['kv_heads'],folder)
    # Frozen implementation replay. Independent direct R/P/flip/tie checks follow separately.
    data={n:{g:{k:np.asarray(v,float) for k,v in cols.items()} for g,cols in rules.items()} for n,rules in y['cal_inputs'].items()}
    for item,replay in [(y,L._tables(pl,data,np.asarray(y['energy'],float))),(z,L.strong(pl,proof['kl']))]:
        for k in ('pred','panel_risks','opposite','ranking'):equal(item[k],replay[k],'frozen replay '+k)
    cost=dict(F=dict(seconds=math.fsum(g['sec'] for g in gpages),pages=12,forward_calls=0),
              D=dict(seconds=math.fsum(f['sec'] for f in fp),pages=12,forward_calls=sum(len(f['calls']) for f in fp),
                     batch_width=10,layout_read_pairs=sum(len(f['order']) for f in fp)))
    audit=dict(fit=fc,tokens=[g['T'] for g in gpages],full_log_sha=hashes,full_result_sha=z['result'],
               geo_json_sha=y['source'],plan_sha=x['plan'],table_sha=x['table'],
               teacher_single_max_kl=max(q['teacher_single'] for f in fp for q in f['calls']),
               teacher_single_max_logit_delta=max(q['max_delta'] for f in fp for q in f['calls']),
               f_denominator=y['denominator'],readers=pl['readers'])
    return pl,cost,audit

def method_data(src,panel,key):
    m=src['panel_risks'][panel][key]
    prior=src['pred'][panel][key]
    rr=src['ranking'][panel][key]
    p0=[z-m['H0'] for z in m['L0']]
    pc=[z-m['H0'] for z in m['LC']]
    r=[a-b for a,b in zip(m['L0'],m['LC'])]
    equal(prior,dict(R=r,P=pc),'frozen R & P')
    close(p0,np.add(r,pc),'P0=R+PC')
    equal(rr['lower_P_deploy'],low(pc),'deployment')
    equal(rr['opposite'],flip(r,pc),'opposite')
    stable0=[];stablec=[]
    l0=src['ranking'][panel]['raw']['leave_one'] if key=='main' else None
    if key=='main':
        equal(p0,src['pred'][panel]['raw']['P'],'prelocked raw F')
    if key in ('main','kl'):equal(src['opposite'][panel],flip(r,pc),'primary opposite')
    for j,item in enumerate(rr['leave_one']):
        equal(item['drop'],j,'LOO order')
        a=[x+y for x,y in zip(item['R'],item['P'])]
        if l0 is not None:
            close(a,l0[j]['P'],'raw F after deletion')
            a=l0[j]['P']
        if key=='kl':
            # KL has no common normalizing energy. Recompute P0 from raw fold means.
            vals=src['cal_inputs']
            arm=panel+'_H'
            def avg(n):return mean([v for i,v in enumerate(vals[n]['0']) if i!=j])
            raw=[avg(panel+'_K'+str(i))-avg(arm) for i in range(len(a))]
            close(a,raw,'raw D after deletion');a=raw
        stable0.append(low(a)==low(p0))
        stablec.append(low(item['P'])==low(pc))
    check(len(stable0)==12,'twelve folds')
    equal(sum(stablec)/12,rr['same_fraction']['P_lo_same'],'original leave-one set')
    return dict(available=True,p0=p0,pc=pc,r=r,w0=chosen(p0),wc=chosen(pc),
                opposite=rr['opposite'],strict_pairs=flip(p0,pc),stable0=sum(stable0)/12,stablec=sum(stablec)/12,
                gap0=gap(p0),gapc=gap(pc),min0=low(p0),minc=low(pc),l0=m['L0'],lc=m['LC'],h0=m['H0'])

def mix_record(row,clean,frozen,group_ids):
    if not row['available']:return row
    equal(clean['ids'],group_ids,'mix source order')
    equal(row['ids'],group_ids,'mix ids')
    equal(row['p0'],frozen['p0'],'mix whole KL')
    equal(row['p0'],clean['p0d'],'mix D input')
    for field in FIELDS:equal(row[field],clean[field],field)
    close(np.divide(row['ec'],row['e0']),row['rho'],'rho')
    close(np.multiply(row['rho'],row['p0']),row['pc'],'product')
    equal(row['wc'],chosen(row['pc']),'mixture selection')
    equal(row['w0'],frozen['w0'],'initial D selection')
    residues=[a-c for a,c in zip(row['p0'],row['pc'])]
    return dict(**row,r=residues,opposite=flip(residues,row['pc']),strict_pairs=flip(row['p0'],row['pc']),
                stable0=frozen['stable0'],stablec=None,gap0=gap(row['p0']),gapc=gap(row['pc']),
                min0=low(row['p0']),minc=low(row['pc']))

def csv_part(cell,panel,group_ids,pl,predictors,stamp,inputs):
    for method,v in predictors.items():
        post=method=='mix'
        ok=v['available']
        direct=method=='F' or method in ['raw','prior','reader','k1','bits','S','Sw','mse','in_kl','floor']
        src='amendment_01/v2/predv2_mix.lock.json' if post else 'predictions.full.lock.json' if method=='D' else 'predictions.local.lock.json'
        for i,id_ in enumerate(group_ids):
            act=pl['panels'][panel]['K'][i]
            row=dict(unit=cell,model=pl['tag'],codec=pl['codec'],panel=panel,group_index=i,source_id=id_,
                     layout=act,layout_sha256=pl['cert'][act]['sha'],readers='+'.join(map(str,pl['readers'][i])),
                     predictor=method,available=ok,reason=v.get('reason',''),
                     lock=src,sha256=inputs[src],utc=stamp['mix'] if post else stamp['D' if method=='D' else 'F'],
                     first_dev_lower_bound=stamp['first_dev_bound'],cal_pages=12 if ok else 0)
            status=(LATE if post else LOCK) if ok else NA
            derived=(LATE if post else DER) if ok else NA
            row.update(status=status,status_R=status,status_Pc=status,
                       status_P0=(LOCK if direct else DER) if ok else NA,
                       status_orig_reverse=status,status_strict_pair=derived,
                       status_choice0=(LOCK if direct else DER) if ok else NA,status_choiceC=status,
                       status_equal_weight_output=derived)
            for k in ('l0','lc','p0','r','pc','w0','wc'):
                row[k]=v[k][i] if ok and k in v else None
            row['h0']=v.get('h0')
            row['residual']=row['p0']-row['r']-row['pc'] if ok else None
            if ok:check(abs(row['residual'])<=1e-13,'residual')
            for k in ('stable0','stablec','gap0','gapc'):row[k]=v.get(k)
            for k in ('opposite','strict_pairs'):
                row[k+'_from_here']='|'.join(group_ids[j] for s,j in v.get(k,[]) if s==i)
            yield row

def run():
    t=time.monotonic(); start=utc()
    inputs,stamp,locks,support,clean,mix=get_inputs()
    stamp['mix']=mix['created_utc']
    a,b,c=locks
    cells={};rows=[];provenance={}
    for cell in CELLS:
        pl,cost,audit=check_cell(cell,locks,support[cell],clean[cell])
        order=ids(pl)
        item=dict(groups=pl['groups'],ids=order,cost=cost,panels={})
        cells[cell]=item; provenance[cell]=audit
        y=b['cells'][cell];z=c['cells'][cell]
        for panel in units:
            methods={('F' if k=='main' else k):method_data(y,panel,k) for k in y['pred'][panel]}
            methods['D']=method_data(z,panel,'kl')
            if 'prior' not in methods:
                check(pl['prior'] is None and cell[0]=='Q','unanticipated prior absence')
                methods['prior']=dict(available=False,reason='Q has no historical whole-source prior')
            if panel=='A150':methods['mix']=mix_record(mix['cells'][cell],clean[cell],methods['D'],order)
            item['panels'][panel]=methods
            rows.extend(csv_part(cell,panel,order,pl,methods,stamp,inputs))
    counts=Counter(r['status'] for r in rows)
    check(sum(len(v['ids']) for v in cells.values())==36 and counts[NA]>=28,'menu size')
    check(len(set((r['unit'],r['panel'],r['source_id'],r['predictor']) for r in rows))==len(rows),'duplicated audit row')
    doc=dict(started_utc=start,created_utc=utc(),inputs=inputs,timing=stamp,cells=cells,
             scope='A150/A22 K-only menus. v2 descriptive only. Mix posthoc on CAL. No DEV U.',
             eps=EPS,pairs='0-based [i,j]. Map through ids. Opposite uses R_i>R_j and PC_i<PC_j. Strict uses P0_i>P0_j and PC_i<PC_j.',
             gaps='Second minus first without dropping ties. Stability compares the entire argmin set after deleting one of 12 already cross-fitted pages.',
             cost_note='12 Geo page times include all local diagnostics and file I/O. 12 Full page times include all arms, BF duplicates and batch padding. Neither includes shared BF extraction and fitting. No speedup measured.')
    receipt=dict(utc=utc(),elapsed=time.monotonic()-t,counts=counts,rows=len(rows),evidence=provenance,
                 max_identity_abs=max(abs(r['residual']) for r in rows if r['available']),
                 full_path='Full layout, same teacher history and T prediction positions, FP64 teacher-first KL over entire final axis. BF teacher duplicated in batch. Full result SHA prelocked. Per-word Full logs additionally hashed in v2. Raw logits not independently replayed.',
                 local_path='Cross-fitted shifts stored in FP32, applied BF16. Replayed NPZ on host. Model denominator is page mean energy + 1e-12. Mix excludes unchanged owners and uses group means before dividing.',
                 provenance_note='Earlier exposure to old and CAL results recorded in received.json. No DEV scores entered this analysis.',
                 status='PASS')
    return doc,rows,receipt

def main():
    check(not any((V/n).exists() for n in ('choices.lock.json','lock_audit.csv','predv2_audit.receipt.json')),'existing v2 outputs')
    doc,rows,receipt=run()
    write(V/'choices.lock.json',doc)
    with (V/'lock_audit.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    receipt['outputs']={n:sha(V/n) for n in ('choices.lock.json','lock_audit.csv')}
    write(V/'predv2_audit.receipt.json',receipt)
    print(receipt['status'],receipt['counts'],receipt['outputs'])
if __name__=='__main__':main()
