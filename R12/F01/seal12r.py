"""No labels. Check all unscored trajectory receipts and compare R11 controls before a separate process can score."""
from audit12r import *
from historical_controls12 import compare
from pathlib import Path
def paths():
    rows=rd(D/'allocation.json')
    return {t:[rows['pilots'][t]['main']if j in (0,24)else rows['rest'][t] for j in range(48)]for t in 'BENMQ'}
def mapping(label):
    rt=rd(D/'allocation.json')
    if label=='P0':return {'P0':paths()}
    if label=='P1':
        g=rd(D/'P1.gate.json')
        return {t:{m:[name]*48 for m,name in rt[t].items()}for t in ('S','D')if g[t]}
    raise ValueError(label)
def nominal(spec):
    out={}
    for phase in spec:
        for t,jobs in spec[phase].items():
            for j,job in enumerate(jobs):
                out[job,j]=phase,t
    return out
def expected_id(phase,tag,j,r):
    common=dict(stage=phase,gpu=DEVICE[tag],j=j,anonymous_parent=W['dev'][j]['parent'],split=W['dev'][j]['group'],generate=generate(r),**r)
    return key(common)
def verify_expected(label,spec):
    catalog=set()
    with direct(D/'jobs.expected.jsonl').open()as f:
        for line in f:
            x=json.loads(line)
            if x['stage']not in spec:continue
            k=x.pop('execution_id');x.pop('run')
            assert k==key(x) and k not in catalog
            catalog.add(k)
    return catalog
def get_prior(tag):return rd(D/'history'/('prior'+tag+'.json'))
def verify(label,dest,physical=False):
    dest=Path(dest);dest.mkdir(parents=True)
    spec=mapping(label);catalog=verify_expected(label,spec);total=len(catalog)
    ledger=[];infos=[];count=Counter();mismatches=[];nprev=0;prevdiff=0.
    max_fp32=0;max_fp64=0.;max_kl=0.;signal=Counter()
    row_hashes={};i=0;maxalias=0;gsrc={};source=nominal(spec)
    if label=='P0':
        cross=rd(D/'audit/cross.pass.json')
        assert cross['passed'] and cross['total']==3620 and cross['execution']==hfile(D/'execution.lock.json')
    for phase in spec:
        for t,jobs in spec[phase].items():
            if label=='P0':
                ref=get_prior(t)
                for co in codeclist(t):
                    if co!='kivi':gsrc[t+'_'+co]=['jobs/'+k for k in jobs]
            want=expected(t,phase)
            for j,job in enumerate(jobs):
                raw,table,a=validate(job,j,phase,t,physical)
                folder=D/'jobs'/a['bank']
                pack=rd(fileok(folder/f'i{j:02d}.pack.json',a['archive']))
                assert pack['ref']==FROZEN[old(t)+f'/i{j:02d}.json']and pack['sealed']<raw['end']
                row_hashes.setdefault(job,{})[str(j)]=a['page']
                if label=='P0':
                    base=compare(ref[j],table)
                    nprev+=base['n'];prevdiff=max(prevdiff,base['maxkl'])
                    mismatches+=[dict(j=j,job=job,**m)for m in base['mismatch']]
                    if physical:
                        for co,segs in pack['rates'].items():
                            for k,o in segs.items():
                                if o['extra']:fileok(folder/'store'/str(j)/(t+'_'+co)/(o['sha']+'.bin'),o['sha'])
                infos.append(a)
                for k,r in want.items():
                    id0=expected_id(phase,t,j,r);catalog.remove(id0)
                    dat=table[k];z=dat['record'];info=dat['charge'];isalias=dat['alias']is not None
                    delta=max(abs(x-y)for x,y in zip(z['kl'],z['kl64']));max_kl=max(max_kl,delta)
                    fp=z.get('tracecheck',{})
                    if 'max'in fp:max_fp32=max(max_fp32,fp['max']['fp32_ratio'],fp['max']['identity_ratio'])
                    if 'fp64'in fp:max_fp64=max(max_fp64,max(fp['fp64'][:2]))
                    if 'oracle_check'in z:
                        m=z['oracle_check']
                        signal[r['impl']+'_n']+=1;signal[r['impl']+'_answer_diff']+=int(not m['same']);signal[r['impl']+'_logit_diff']+=int(not m['logits'])
                    ledger.append(dict(execution_id=id0,j=j,tag=t,phase=phase,key=k,unique=int(not isalias),alias=dat['alias']or'-',
                        elapsed=dat['elapsed'],sha=key(dat),file=info['sha'],bytes=info['bytes'],readout=info['effective_blocks'],path=info['method']))
                    count[phase+'_logical']+=1
                    count[phase+'_physical']+=int(not isalias)
                    count[phase+'_generated']+=int(generate(r))
                    count[phase+'_actual_generated']+=int(generate(r)and not isalias)
                i+=1
                if i%12==0:print(phase,t,j,len(ledger),len(mismatches),max_fp32,flush=True)
    assert not catalog and len(ledger)==total
    if infos:
        put_csv(dest/'unscored.csv.gz',ledger);put_csv(dest/'pages.csv',infos)
    result=dict(stage=label,plan=spec,rows=row_hashes,totals=count,physical=physical,
        inputs={str(p.name):hfile(p)for p in dest.glob('*.csv*')},old_n=nprev,old_max=prevdiff,old_mismatch=mismatches,max_fp32=max_fp32,max_fp64=max_fp64,
        KL32_vs64=max_kl,BL=signal,geometry=gsrc,at=utc(),matrix_sha=hfile(D/'jobs.expected.jsonl'))
    save(dest/'audit.json',result)
    print('verification',count,'errors',len(mismatches),max_fp32,max_fp64,dict(signal),flush=True)
    if mismatches:print(mismatches[:3],flush=True)
    assert not mismatches
    return result
def commit(label,dir0):
    dest=direct(D/dir0);u=rd(dest/'audit.json')
    assert u['stage']==label and u['physical']and not u['old_mismatch'] and u['max_fp32']<=1.
    assert u['matrix_sha']==hfile(D/'jobs.expected.jsonl')
    for f,s in u['inputs'].items():fileok(dest/f,s)
    for (job,j),(phase,tag)in nominal(u['plan']).items():
        f=D/'jobs'/job/f'i{j:02d}.json'
        fileok(f,u['rows'][job][str(j)])
    if label=='P0':
        assert rd(D/'audit/cross.pass.json')['passed']
        assert u['totals']['P0_logical']==86880 and u['totals']['P0_generated']==68448
        geom=rd(D/'results/geometry/geo12_receipt.json')
        assert geom['complete']
    lock=dict(phase=label,complete=True,allow=W_HASH,n_dev=48,n_cal=12,questions=hfile(D/'audit/questions.json'),offsets=hfile(D/'audit/offsets.json'),
        execution_lock=hfile(D/'execution.lock.json'),proof=hfile(dest/'audit.json'),folder=dir0,stage_detail=u['totals'],at=utc(),n_independent=0)
    print('receipt',label,save(D/(label+'.receipt.json'),lock))
if __name__=='__main__':
    label,job=sys.argv[1:3]
    if 'commit'in sys.argv:commit(label,job)
    else:
        q=verify(label,D/job,True)
        if label=='P0':
            from geo12_summary import summarize
            summarize(q['geometry'],'results/geometry')
