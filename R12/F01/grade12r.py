"""The only F01 process allowed to read labels; requires signed numeric receipts from the GPU host."""
from seal12 import *
import metric12
def decode_verified(val,j,grade):
    assert val['fixed_history'][0]==val['hist'][0]
    result=grade(j,val)
    assert len(result)==11
    if j in (0,24):assert val['retokenized']
    return result
def score(label,signature,dest):
    receipt=rd(fileok(D/(label+'.receipt.json'),signature))
    assert receipt['complete']and receipt['n_independent']==0 and receipt['phase']==label
    folder=D/receipt['folder']
    frozen=rd(fileok(folder/'audit.json',receipt['proof']));assert frozen['stage']==label
    assert not frozen['old_mismatch'] and frozen['physical']
    assert frozen['matrix_sha']==hfile(D/'jobs.expected.jsonl')
    spec=frozen['plan'];catalog=verify_expected(label,spec)
    for (job,j),(p,t)in nominal(spec).items():
        fileok(D/'jobs'/job/f'i{j:02d}.json',frozen['rows'][job][str(j)])
    # Only now open the exact 96 original development labels, indexed in the earlier sealed row map.
    grade=metric12.unlock(signature,label)
    dest=D/dest;dest.mkdir(parents=True)
    output=[];diagnostic=[];mixed=[];arithmetic=[];summ=[];add=[];coverage=[];audit=[];tech=Counter()
    for phase in spec:
        for tag,jobs in spec[phase].items():
            targets=expected(tag,phase)
            for j,job in enumerate(jobs):
                pack=frozen['rows'][job][str(j)];x=rd(fileok(D/'jobs'/job/f'i{j:02d}.json',pack))
                rawdoc=W['dev'][j];assert x['src']==rawdoc['src']and x['qids']==rawdoc['qids'] and x['j']==j
                for cell,part in x['cells'].items():
                    if part['additive']:
                        for impl,s in part['additive'].items():
                            add.append(dict(j=j,impl=impl,**{k:s[k]for k in ('KL_full_add','KL_add_full','gap_max','gap_rms')}))
                    for token,checks in part['checks'].items():
                        g,bg=token.split('.')
                        for mode,row in checks.items():
                            for turn in range(2):arithmetic.append(dict(j=j,cell=cell,group=g,background=bg,mode=mode,turn=turn,**{k:v[turn]for k,v in row.items()}))
                    for name0,rec in part['records'].items():
                        e=rec['record'];t=targets[name0]
                        id0=expected_id(phase,tag,j,t);catalog.remove(id0)
                        score0=decode_verified(e,j,grade)if generate(t)else {}
                        cores=dict(execution_id=id0,anonymous_parent=rawdoc['parent'],j=j,split=rawdoc['group'],run='F01',**t)
                        a=rec['charge']
                        z=dict(**cores,**score0,KL=sum(e['kl'])/2,KL_1=e['kl'][0],KL_2=e['kl'][1],KL64=sum(e['kl64'])/2,
                              KL_T=sum(e['KL_T'])/2 if 'KL_T'in e else None,E=e.get('E'),
                              file_sha=a['sha'],bytes=a['bytes'],effective=a['effective_blocks'],method=a['method'],
                              mixed=int(a.get('mixed',False)),diagnostic=int(a.get('uses_original',False)or a['shift']=='ORACLE'),
                              elapsed=rec['elapsed'],alias=rec['alias']or'-',source_digest=key(rec))
                        output.append(z)
                        if 'tracecheck'in e:
                            q=e['tracecheck'];m=q.get('max',{})
                            diagnostic.append(dict(**cores,**m,reads='|'.join(map(str,q['readers'])),calls=q['calls'],fp64=json.dumps(q.get('fp64')),scaled=json.dumps(q.get('scaled'))))
                            if 'oracle_check'in e:
                                v=e['oracle_check']
                                audit.append(dict(**cores,same=v['same'],same_logits=v['logits'],maxkl=v['maxkl']))
                        if 'sequence'in e:
                            a0=e['sequence']
                            row=dict(**cores)
                            for i,u in enumerate(a0):
                                v=e['fork'].get(str(i))
                                row['steps'+str(i+1)]=len(u['ids']);row['stop'+str(i+1)]=int(e[['first','own'][i]]['eos'])
                                row['min_gap'+str(i+1)]=min(a[2]for a in u['top'])
                                row['first_gap'+str(i+1)]=u['top'][0][2]
                                row['first_diff'+str(i+1)]=v['index']if v else -1
                                for field in ('ref','arm','same'):row[field+str(i+1)]=v.get(field)if v else None
                            summ.append(row)
                            if j in [0,24]and t['impl']=='native'and t['panel']=='A'and t['decoder']=='FIT':
                                assert e['retokenized']
                                assert score0==grade(j,e)
                                tech['old_scoring_token_checks']+=1
                if (j+1)%12==0:print(phase,tag,j,len(output),flush=True)
    assert not catalog
    for ph in spec:
        n=sum(1 for rec in output if (rec['panel']==ph if label=='P1'else ph=='P0'))
        assert n==receipt['stage_detail'][ph+'_logical']
    assert len(output)==sum(receipt['stage_detail'][ph+'_logical']for ph in spec)
    for seq,file in ((output,'anonymous.csv.gz'),(diagnostic,'numerics.csv.gz'),(arithmetic,'references.csv.gz'),(summ,'turns.csv.gz'),(add,'additive.csv'),(audit,'BL.csv')):
        if seq:put_csv(dest/file,seq)
    # Independent source for primary re-evaluation is the unrounded, per-execution numeric receipt, with no predictions or answer strings.
    with gzip.open(dest/'scored.jsonl.gz','xt',encoding='utf8')as out:
        for z in output:out.write(json.dumps(z,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
    save(dest/'score.receipt.json',dict(reader=grade.receipt,input_sha=signature,at=utc(),phase=label,technical=tech,rows=len(output),sources={p.name:hfile(p)for p in dest.iterdir()}))
    print('scored',label,len(output))
if __name__=='__main__':score(*sys.argv[1:])
