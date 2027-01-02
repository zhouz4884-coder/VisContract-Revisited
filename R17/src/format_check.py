"""One Llama-only sensitivity check after observing format failure.
Same 96/48 parents, no search over prompts, no extension of generation.
Only add an instruction at the end of the user question. The cache already
exists when the added instruction is read. Original benchmark stays unchanged.
"""
import jobs17 as core
from jobs17 import *
from loader_L import load
from support17 import inputs
from render16 import _template
from read17 import material,render as native_render
TASKS={'letter':'00 Wnative 10 01 11 V full full_repair full_ctrl',
       'natural':'00 Wnative 11 V full full_repair full_ctrl'}
def amend(m,x,orders,role='r',direct=False):
    assert m.tag=='L' and not direct and x['style'] in TASKS
    d=native_render(m,x,orders,role,direct)
    ty='the exact field value' if x['style']=='natural' else 'one digit'
    instruct='\nRespond with just '+ty+' and nothing else. Do not explain.'
    intro,p,v,spans,questions=material(x,orders[0],role,direct)
    def tokenize(q):
        s=_template(m.proc,m.tag,intro+p+v+q)
        toks=m.proc.tokenizer.encode(s,add_special_tokens=False)
        assert toks[:d.n]==d.pre[0].tolist()
        return toks[d.n:]
    assert d.q==[tokenize(q)for q in questions]
    d.q=[tokenize(q+instruct)for q in questions]
    if x['style']=='letter':assert len(set(map(len,d.q)))==1
    return d

def run(only):
    stamp=time.monotonic()
    pending=rd('formal/format.json');f='formal/lock_L.json'
    assert pending['lock']==digest(f)and pending['script']==digest(__file__)
    assert Path('formal/L.sealed').exists()
    spec=rd(f)
    for path,h in spec['files'].items():assert digest(path)==h
    sel=rd('runtime/cal_L.json')
    assert digest('runtime/cal_L.json')==spec['models']['L']['refs']['runtime/cal_L.json']
    m=load('L')
    assert all(m.info[k]==spec['models']['L']['env'][k]for k in ('tr','torch','slots','source','eos'))
    e=Model(m)
    core.render=amend
    top=Path('private/format_L')
    for panel,labels in TASKS.items():
        if panel!=only:continue
        start=time.monotonic();root=top/panel
        samples=inputs(panel);planned=Path('formal/'+panel+'_prediction.jsonl')
        assert digest(planned)==spec['panels'][panel]['prediction']
        pred=[json.loads(x) for x in planned.read_text().splitlines()]
        assert len(samples)==len(pred)==spec['panels'][panel]['n']
        for repeat in (False,True):
            for j,x in enumerate(samples):
                if repeat and j%8:continue
                assert hashlib.sha256(dump(x).encode()).hexdigest()==pred[j]['source_sha']
                doc=root/'rows'/(x['pid']+'.json')
                proof=root/'repeats'/doc.name
                if (proof if repeat else doc).exists():continue
                old=rd('out/L/'+panel+'/rows/'+doc.name)
                olddiag=old['diag']
                z=measure(e,x,labels.split(),sel,False,False)
                d=z['diag']
                assert all(d[k]==olddiag[k]for k in ('layer','span','code','rope','sham')) and d['sham']==0
                assert all(u>v for u,v in zip(d['q_length'],olddiag['q_length']))
                if repeat:
                    assert z['obs']==rd(doc)['obs']
                    put(proof,dict(sha=digest(doc)))
                else:
                    put(doc,dict(**z,lock=digest('formal/format.json'),at=time.time()))
                print(panel,'replay' if repeat else 'main',j+1,round(time.monotonic()-start,1),round(d['sec'],1),flush=True)
        dest=root/'observations.jsonl'
        times=[]
        if not dest.exists():
            tmp=root/'merge.part'
            with tmp.open('xb')as fp:
                for j,x in enumerate(samples):
                    doc=root/'rows'/(x['pid']+'.json')
                    r=rd(doc)
                    if j%8==0:assert rd(root/'repeats'/doc.name)['sha']==digest(doc)
                    assert r['lock']==digest('formal/format.json') and r['at']>pending['at']
                    times.append(r['at'])
                    assert len(r['obs'])==36*len(labels.split())
                    for line in r['obs']:fp.write((dump(line)+'\n').encode())
            os.link(tmp,dest);tmp.unlink()
            put('formal/format_'+panel+'.json',dict(name=panel,n=len(samples),first=min(times),last=max(times),
                lock=digest('formal/format.json'),digest=digest(dest),arms=labels.split(),
                repeats=len(samples[::8]),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))
    print('COMPLETE',time.monotonic()-stamp,flush=True)

def export():
    import zipfile,stats17
    out=Path('private/f01format')
    for k in TASKS:
        receipt=Path('formal/format_'+k+'.json')
        while not receipt.is_file():time.sleep(15)
        rr=rd(receipt)
        assert rr['lock']==digest('formal/format.json') and rr['n']==rr['repeats']*8
        raw=Path('private/format_L')/k/'observations.jsonl'
        ty='formal/'+k+'_truth.jsonl'
        assert digest(ty)==rd('formal/lock_L.json')['panels'][k]['truth']
        assert digest(raw)==rr['digest']
        table,values=stats17.evaluate(ty,raw)
        table['analysis']='Exploratory Llama response-format check, same parents. Intervals are descriptive.'
        folder=out/'L'/('format_'+k)
        for label,y in [('summary',table),('contrasts',values)]:
            p=folder/(label+'.json')
            if not p.exists():put(p,y)
            else:assert rd(p)==y
        print(k,'ok',flush=True)
    with zipfile.ZipFile(str(out)+'.zip','x',zipfile.ZIP_DEFLATED)as z:
        for file in sorted(out.rglob('*.json')):z.write(file,file.relative_to(out))
    print('sha256',digest(str(out)+'.zip'))
if __name__=='__main__':
    if sys.argv[1]=='L':
        assert sys.argv[2] in TASKS
        with torch.no_grad():run(sys.argv[2])
    elif sys.argv[1]=='export':export()
