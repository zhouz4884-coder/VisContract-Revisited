"""Post hoc decomposition of directional specificity and exact reversal.
Uses frozen development grids. Exports anonymous aggregated scores only.
No selection of questions based on the success of any perturbation.
"""
from pathlib import Path
import sys,json,zipfile,hashlib,time
import stats17 as st
from stats17 import np,require
from tables17 import digest
def load(f):return json.loads(Path(f).read_bytes())
def directions(d):
    right=lambda k:d.y[k]==st.RR
    raw=d.y['11']
    moved=raw>=3
    target=raw==st.WW
    valid=(raw>=0)&(raw!=st.RR)
    both=right('00')&right('Wnative')
    return dict(two_correct=both,wrong=~right('11'),wrong_valid=valid,competitor=moved,predicted=target,
        specified=both&target,alternative=both&moved&~target,unpredicted=both&valid&~target,
        valid=both&valid,unscored=both&(raw<0))
class Row:
    val,rate=st.Parent.val,st.Parent.rate
    def __init__(self,d,mode):
        self.values,self.counts,self.ratios={},{},set()
        ev=directions(d)
        for name,z in ev.items():self.rate(name,z)
        self.rate('precision_among_three',ev['predicted'],ev['competitor'])
        self.val('A',ev['predicted'].astype(float)-.5*(ev['competitor']&~ev['predicted']))
        require(abs(self.values['A']-d.values['11.A'])<1e-12,'counter mismatch')
        if mode=='letter':
            restore=d.restored==st.RR
            same=d.y['fixctrl']==st.RR
            self.val('selectivity',d.values['fix.selective'])
        else:
            restore=d.correct['all_out']
            same=d.y['all_in']==d.y['11']
        for key in ('specified','alternative','unpredicted','valid'):
            event=ev[key]
            self.rate(key+'.restored',event&restore)
            self.rate(key+'.restored_cond',restore,event)
            if mode=='letter':
                self.rate(key+'.control',event&same)
                self.val(key+'.net',event*(restore.astype(float)-same))
            else:
                self.rate(key+'.same',event&same)
                self.rate(key+'.same_and_restored',event&same&restore)
                self.rate(key+'.both_cond',same&restore,event)
        if mode=='pulse':
            self.rate('out_damage_both',ev['two_correct'] & d.correct['11'] & ~restore)
def audit(t,mode):
    root=Path('out')/t/'letter'if mode=='letter'else Path('private/pulse_'+t)
    truth=Path('formal')/('letter_truth.jsonl' if mode=='letter' else 'deep_truth.jsonl')
    f=root/'observations.jsonl'
    h=load(root/'complete.json')['sha'] if mode=='letter'else load('formal/pulse_'+t+'.json')['digest']
    require(digest(f)==h,'raw digest mismatch')
    where='formal/lock_L.json'if t=='L'else'formal/lock.json'
    assert digest(truth)==load(where)['panels']['letter' if mode=='letter'else'deep']['truth']
    truth0,obs,arms,natural=st.read_inputs(truth,f)
    assert not natural
    parents=[]
    for pid in sorted(truth0):
        row=Row(st.Parent(truth0[pid],obs.pop(pid),arms,False),mode)
        parents.append((truth0[pid]['rows'][0]+1,row))
    out={}
    for k in range(5):
        group=[r for start,r in parents if start==k or k==0]
        assert len(group)==(96 if mode=='letter'else 48)//(4 if k else 1)
        metrics,raw=st.infer(group,list(range(len(group))))
        out[str(k)]=dict(n=len(group),metrics=metrics)
        if k==0:
            output=dict(analysis='Post hoc study of activity start. 0 pools parents and 1 to 4 are separate strata. No causal interpretation of stratum differences.',
                arms=mode,raw_sha=h,source=digest(__file__),bootstrap='50,000 percentile paired by parent, seed 170113. Conditional means are ratios of counts. Degenerate intervals or missing resamples cannot establish a direction.',
                meanings=dict(competitor='Any of the three designated distractors, regardless of original correctness.',
                 precision_among_three='Predicted error among outputs equal to a designated distractor.',
                 specified='Both originals correct, 11 gives predicted error.',
                 alternative='Both correct, 11 gives one of the other two distractors.',
                 unpredicted='Both correct, 11 gives any of the four other wrong candidate values.',
                 valid='Both correct, 11 gives any of five wrong candidate values, complete and stopped.',
                 letter='restored uses a new reordered natural donor. control changes two inactive records.',
                 pulse='same uses exact same wrong value in all_in and 11. restored requires all_out correct. both_cond is conditional on the named event.',
                 ratios='All event names without _cond except precision_among_three use all cells as denominator. Unscored includes unfinished and out-of-candidate answers.'),
                groups=out)
            anonymous=dict(start=[start for start,r in parents],**raw)
    return output,anonymous
if __name__=='__main__':
    d=Path('private')/sys.argv[1]
    for t in 'QEL':
        for mode in ('letter','pulse'):
            if mode=='pulse':
                while not Path('formal/pulse_'+t+'.json').exists():time.sleep(15)
            summary,c=audit(t,mode)
            for key,v in [('summary',summary),('contrasts',c)]:
                f=d/t/('resolution_'+mode)/(key+'.json')
                f.parent.mkdir(parents=True,exist_ok=True)
                st.write_once(f,v)
            print('ok',t,mode,flush=True)
    with zipfile.ZipFile(str(d)+'.zip','x',zipfile.ZIP_DEFLATED)as w:
        for path in sorted(d.rglob('*.json')):w.write(path,path.relative_to(d))
    print('sha256',digest(str(d)+'.zip'))
