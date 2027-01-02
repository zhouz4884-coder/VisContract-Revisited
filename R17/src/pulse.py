"""Exploratory single-read interventions, frozen after inspecting Q and E, before any pulse runs.
Never change the original lock, arm results, eligibility or calibration choices.
"""
from jobs17 import *
from support17 import inputs
from loader17 import load
from loader_L import load as third
ARMS="all_in all_out one_in one_out head_in head_out head_in_ctrl head_out_ctrl head_in_wrong head_out_wrong".split()
class Once(Model):
    # The generator takes a fully formed prefix plus exactly the last prompt token.
    # The output query's own newly computed KV remains in the state. Undo only
    # the pulse to the external evidence K before consuming any generated token.
    revert=None
    def step(self,x,xs=None,extra=None,hide=None,op=None):
        h,ck=super().step(x,xs,extra,hide,op)
        old=self.revert
        if old is not None:
            self.revert=None
            n=self.o.n
            assert x.size(1)==1 and all(k.size(2)>n+1 for k,v in ck)
            ck=[(torch.cat([k0,k[:,:,n:]],2),v) for (k,v),(k0,_) in zip(ck,old,strict=True)]
        return h,ck

def assess(e,x,sel):
    t=e.m.tag; old=rd('out/'+t+'/deep/rows/'+x['pid']+'.json')
    base=['00','01','11']
    ref=[d for d in old['obs'] if d['arm'] in base+['Wnative']]
    assert len(ref)==144
    m=e.m
    d=render(m,x,[read_order(x,i) for i in range(6)])
    w=render(m,x,[write_order(x,i) for i in range(6)],'w')
    assert d.q==w.q and torch.equal(d.pre[:,d.v0:],w.pre[:,w.v0:])
    src=e.encode(w);live=e.encode(d)
    records=[];patches=collections.defaultdict(list)
    query=torch.tensor(d.q,device='cuda').repeat(6,1)
    code=sum(d.slots,[])
    rest=[p for p in code if p not in d.slots[x['focus']]]
    assert len(code)==6 and len(rest)==5 and e.rope==0
    # arm -> (background at all other positions, source for the first decision)
    path=dict(all_in=('00','11'),all_out=('11','00'),one_in=('01','11'),one_out=('11','01'))
    for r in range(6):
        native=take(live,[r]*6)
        states={'00':native,'01':transplant(native,src,rest)[0],'11':transplant(native,src,code)[0]}
        prefix={a:fan(states[a],3) for a in base}
        pre={a:sub(e.step(query[:,:-1],prefix[a])[1],slice(d.n,None)) for a in base}
        def evaluate(a,b,op=None):
            # a governs earlier question steps, and the evidence seen after the first decision.
            # The evidence is indistinguishable outside the six value-position K vectors.
            e.revert=prefix[a]
            out=e.generate(query[:,-1:],join(prefix[b],pre[a]),8,op)
            assert e.revert is None
            return [{k:out[k][3*j:3*j+3] for k in ('answers','tokens','stopped','scores')}for j in range(6)]
        for lab in base:
            test=evaluate(lab,lab)
            target=[v for v in ref if v['arm']==lab and v['r']==r]
            assert [v['w'] for v in target]==list(range(6))
            assert match(test,target) and all(i['answers']==j['answers'] for i,j in zip(test,target)),('identity',lab,r)
        for arm in ARMS:
            if arm in path:
                ans=evaluate(*path[arm])
            else:
                inbound=arm.startswith('head_in')
                name='01' if inbound else '11'
                f=edit(d,src if inbound else native,sel,arm,r,patches[arm])
                ans=evaluate(name,name,f)
            records.extend(branch(x,t,arm,r,j,z)for j,z in enumerate(ans))
        del prefix,pre,states,native
    assert len(records)==360 and all(len(patches[a])==6 for a in ARMS if a.startswith('head'))
    for v in ref+records:v['candidate_ids']=list(d.cand)
    return dict(obs=ref+records,patches=patches)

def run(t):
    lockfile='formal/lock_L.json' if t=='L' else 'formal/lock.json'
    spec=rd(lockfile);ps=rd('formal/pulse.json')
    assert ps['code']==digest(__file__) and ps['lock'][t]==digest(lockfile)
    for f,h in spec['files'].items():assert digest(f)==h
    assert digest('formal/deep_truth.jsonl')==spec['panels']['deep']['truth']
    assert digest('formal/deep_prediction.jsonl')==spec['panels']['deep']['prediction']
    assert digest('runtime/cal_'+t+'.json')==spec['models'][t]['refs']['runtime/cal_'+t+'.json']
    assert Path('formal/'+t+'.sealed').exists() and spec['panels']['deep']['n']==48
    sel=rd('runtime/cal_'+t+'.json')
    root=Path('private/pulse_'+t)
    start=time.monotonic()
    m=(third if t=='L'else load)(t)
    assert all(m.info[k]==spec['models'][t]['env'][k] for k in ('source','tr','torch','eos','slots'))
    e=Once(m);rows=inputs('deep')
    planned=[json.loads(k) for k in Path('formal/deep_prediction.jsonl').read_text().splitlines()]
    assert len(rows)==len(planned)==48
    for rep in (False,True):
        for j,x in enumerate(rows):
            if rep and j%8:continue
            assert planned[j]['source_sha']==hashlib.sha256(dump(x).encode()).hexdigest()
            file=root/'rows'/(x['pid']+'.json')
            proof=root/'replays'/file.name
            if (proof if rep else file).is_file():continue
            started=time.time()
            obj=assess(e,x,sel)
            if rep:
                assert obj['obs']==rd(file)['obs']
                put(proof,dict(sha=digest(file),n=len(obj['obs'])))
            else:put(file,dict(**obj,start=started,sec=time.time()-started,lock=digest('formal/pulse.json')))
            print(t,'replay'if rep else'run',j+1,round(time.monotonic()-start,2),flush=True)
    dest=root/'observations.jsonl'
    proof={};logs=collections.defaultdict(list);time0=[]
    with dest.open('xb')as f:
        for j,x in enumerate(rows):
            file=root/'rows'/(x['pid']+'.json')
            o=rd(file);assert o['lock']==digest('formal/pulse.json') and o['start']>ps['at']
            time0.append(o['start'])
            assert len(o['obs'])==504
            if j%8==0:
                assert rd(root/'replays'/file.name)['sha']==digest(file)
                proof[j]=digest(file)
            for arm,rows0 in o['patches'].items():
                for item in rows0:
                    assert item['ok']
                    for k in ('source_norm','score_norm','delta_norm','tv','mass0','mass1'):
                        if k in item:logs[arm+'.'+k].append(float(item[k]))
            for v in o['obs']:f.write((dump(v)+'\n').encode())
    put('formal/pulse_'+t+'.json',dict(lock=digest('formal/pulse.json'),tag=t,first=min(time0),end=time.time(),
        seconds=time.monotonic()-start,layer=sel['layer'],n=48,arms=ARMS,native_checks=48*108*3,repeats=proof,
        patch_means={k:np.mean(v) for k,v in logs.items()},digest=digest(dest),peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    with torch.no_grad():run(sys.argv[1])
