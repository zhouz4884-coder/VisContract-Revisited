"""Input, method, cells and fixed-feature receipts. Never reads task labels or scored outcomes."""
from pathlib import Path
import sys,os,json,hashlib,datetime,collections,math
import guard12 as g
import stat13_core as st
Z=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def seal(p,x):
    with p.open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)
    return sha(p)
def info(f):return dict(file=str(f.relative_to(Z)),sha=sha(f))
def chk(f,item):assert sha(f)==item
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def base():
    import subprocess as sp
    names='goal.md runner13.sh base13b.py fixed13final.py pre13c.py hook13c.py hook13f.py pre13f.py fixed13h.py pre13h.py hookmain.py runmain.py geo13final.py opt13final.py nv13final.py rand13.py stat13.py stat13_core.py stat13_predict.py protocol13.py analysis13.py'.split()
    code={f:sha(Z/f)for f in names}
    assert code['goal.md']=='55092f908fd2b4e90ca48d9d8b7d5a4eab67710582e2853c03dcbc5b58cb5441'
    assert g.W_HASH=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
    assert len(g.W['cal'])==12 and len(g.W['dev'])==48
    assert [r['group']for r in g.W['dev']]==['DEV2']*24+['DEV1']*24
    assert len(set(v['parent'] for k in ('dev','cal')for v in g.W[k]))==60
    assert all(len(v['qids'])==2 for v in g.W['dev']) and all('qid'in v for v in g.W['cal'])
    pre=g.rd(g.fileok(g.D/'audit/preflight.json','9ef3c956799c23cbd184a9cdbb3e01cdd8a4d5e55d3363fc2f973f95288ddd2a'))
    assert pre['allow']==g.W_HASH and pre['n_independent']==0
    meta=dict(version='R13.F01.final-v2',at=now(),seeds=[1301,1302,1303],seed=st.SEED,bootstrap=st.SHA,
        official_root='VisContract-Revisited@09d7f7fcf7676612dfa012a6dc52a59692dd6cf6',
        allow=g.W_HASH,cal=[g.key(x) for x in g.W['cal']],dev=[g.key(x)for x in g.W['dev']],
        cal_amendment='CAL has one authorised question per page, one real first prediction. DEV two, no other rows.',
        notes='CAL pilot jitter alignment: Gemma scale 1, Qwen post-matmul scale 128^(-0.5) using recovered BF16 q and exact rescaling check. Generated interventions use FP64 QK order and FP64 analytic displacement over native BF16 shape carrier. SDPA and original window/prefix replay. Sensitivity via FP32 fixed/free rankings, independent gather checks and reverse ties; ported CPU reference validated independently. No unapproved rows.',
        independence='No new task scores known. CAL only decides Q, CL, CH. No scoring until inputs and all primary model-page outputs are sealed.',
        controls='CAL any bad eta in a family below 0.2 or nonfinite selects random for that family/side. DEV fixed-history gate + simultaneous reverse-tie U reversal/decision sensitivity only demotes. Random coverage >=0.9 per seed per model.',
        decision='FA 6; FB 10; FS T P R S Q(trigger); FM 22. Technical failures fixed first. Follow up T > R > S > P > Q, else equal-length if FA, else STOP.',
        prediction='gL. Single OOF MAE(d2)-MAE(BF). 2 folds by parent refit 50000. Additional descriptive top1 change, delta visual KL to BF, terminal KL gain. Drop layers if denominator <=1e-12.',
        endpoints=[0,1,24,25],cross=[0,24],controls_seeds=[1301,1302,1303],
        task_replay='no unsealing independent data',code=code,
        host=sp.check_output(['nvidia-smi','--query-gpu=name,driver_version,uuid,memory.total','--format=csv'],text=True),
        upstream={n:g.hfile(g.D/n) for n in ('execution.lock.json','calibration.lock.json','protocol.lock.json','P1.gate.json','metric12.py','P0.receipt.json')})
    print('protocol',seal(Z/'protocol.lock.json',meta))
def lock(prep,cross):
    check()
    plans=read(Z/prep);X=read(Z/cross)
    result={};features=[];plan={}
    for m in 'BENMQ':
        root=Z/plans[m]/m; swap=Z/X[m]/m
        env=read(root/'env.json');other=read(swap/'env.json')
        assert env['device']!=other['device'] and other['prior_env']==env['prior_env']
        assert env['allow']==other['allow']==g.W_HASH
        assert (root/'finished.json').is_file() and (swap/'finished.json').is_file()
        for active_env in [env,other]:
            script=Path(active_env['argv'][0]).name
            assert script in ('pre13c.py','pre13f.py','pre13h.py')
            for nm in ['base13b.py','fixed13h.py' if script=='pre13h.py' else 'fixed13final.py',script,'hook13c.py' if script=='pre13c.py' else 'hook13f.py','geo13final.py','opt13final.py','nv13final.py']:
                assert active_env['versions'][nm]==sha(Z/nm),nm
        c=root/'cal'/'summary.json';cal=read(c)
        s=root/'features'/'summary.json';dev=read(s)
        assert cal['n_pages']==12 and dev['n_pages']==48 and cal['Q']['trigger'] is not None
        entry=dict(calibration=info(c),dev=info(s),env=info(root/'env.json'),cross=info(swap/'env.json'),setup=plans[m],
             control_cal=cal['eta'],control_dev=dev['eta'],bounds=cal['Q'],denominator=cal['denom'],cross_checks=[],features={},cal=[])
        for j in range(12):
            f=root/'cal'/f'p{j:02d}.json'
            entry['cal'].append(info(f))
            if j<4:assert read(f)['endpoint']
        for j in range(48):
            f=root/'features'/f'p{j:02d}.json'
            rec=read(f)
            assert rec['j']==j and rec['tag']==m and rec['receipt']['12'][0]==rec['receipt']['21'][0]
            if j in (0,24,1,25):
                for n in ['LLL','21','HHH']:assert all(rec['endpoint'][n]['eq'].values())
                if j in (0,24):
                    cfile=swap/f'cross{j:02d}.json'
                    compare=read(cfile)['items']
                    for n in ['LLL','21','HHH']:assert compare[n]['sign']==rec['endpoint'][n]['sign'] and all(compare[n]['eq'].values())
                    entry['cross_checks'].append(info(cfile))
            features.append(dict(model=m,j=j,**rec['detail']['features']))
            entry['features'][j]=info(f)
        result[m]=entry
    for k,models in st.GROUPS.items():
        inv={end:all(result[m]['control_cal'][end]['pass'] for m in models) for end in 'LH'}
        use_q=any(result[m]['bounds']['trigger'] for m in models)
        arms=list(st.ARMS)+(['Q'] if use_q else [])+[end+'R'+str(seed) for end in 'LH' if not inv[end]for seed in [1301,1302,1303]]
        for m in models:
            result[m].update(arms=arms,control_inverse=inv,ordered=use_q)
        plan[k]=dict(models=models,arms=arms,control_inverse=inv,ordered=use_q)
    sec=seal(Z/'predictors.json',features)
    cells=[[m,i,a]for m in 'BENMQ'for i in range(48) for a in result[m]['arms']]
    units=seal(Z/'cells.json',cells)
    item=dict(protocol=sha(Z/'protocol.lock.json'),at=now(),groups=plan,models=result,
              predictors=sec,n=len(cells),cells=units,pre=info(Z/prep),swap=info(Z/cross))
    print('LOCKED',seal(Z/'predictions.lock.json',item),len(cells),plan)
def check():
    for n,h in read(Z/'protocol.lock.json')['code'].items():chk(Z/n,h)
def finish(path,label='main'):
    check()
    lock=read(Z/'predictions.lock.json')
    chk(Z/'protocol.lock.json',lock['protocol']);chk(Z/'cells.json',lock['cells']);chk(Z/'predictors.json',lock['predictors'])
    locs=read(Z/path)
    rows={};n=0
    follow=label=='extra'
    op=read(Z/'followup.lock.json') if follow else {}
    tags=op['tags']if follow else 'BENMQ'
    for m in tags:
        rows[m]={}
        for j in range(48):
            loc=locs[m]
            sp=loc if isinstance(loc,str) else loc[str(j)]
            base=Z/sp/m;f=base/f'i{j:02d}.json'
            arm=op['arms']if follow else lock['models'][m]['arms']
            receipt=read(f.with_suffix('.ok'))
            assert receipt['sha']==sha(f) and receipt['ids']==g.key(arm) and receipt['n']==len(arm)
            rows[m][j]=info(f);n+=len(arm)
    if not follow:assert n==lock['n']
    print('complete',seal(Z/(label+'.receipt.json'),dict(at=now(),n=n,predictions=sha(Z/'predictions.lock.json'),rows=rows)))
if __name__=='__main__': {'base':base,'lock':lock,'finish':finish,'check':check}[sys.argv[1]](*sys.argv[2:])
