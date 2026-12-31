"""Read-only audit from released xi_B.json / xi_Q.json; Python stdlib only.
Run python -B xi15_check.py [path-to-public-directory]."""
from pathlib import Path
from statistics import fmean
from collections import Counter
import sys, json, math, hashlib
ACTIONS=('raw','half','full','equal','lo','hi','exact')
PAIRS={'temperature':('raw','full'),'half_to_full':('half','full'),'sharp':('lo','hi')}
def check(a,why):
    if not a:raise ValueError(why)
def same(x,y,msg='difference',tol=1.e-9):
    check(abs(x-y)<=tol*(1+abs(x)+abs(y)),(msg,x,y))
def each(x):
    if isinstance(x,dict):
        for v in x.values():yield from each(v)
    elif isinstance(x,list):
        for v in x:yield from each(v)
    elif isinstance(x,float):yield x
def closer(u,v,eps=1.e-8):
    return int(u<v-eps)
def stage_values(r,stage):
    return r['post'][stage] if stage in r['post'] else r[stage]
def stat(xs):
    return dict(avg=fmean(xs),positive=sum(x>1.e-10 for x in xs),negative=sum(x< -1.e-10 for x in xs),
                lo=min(xs),hi=max(xs),lo_without_best=(sum(xs)-max(xs))/(len(xs)-1),
                hi_without_worst=(sum(xs)-min(xs))/(len(xs)-1))
def audit(path,tag):
    src=path/('xi_'+tag+'.json')
    d=json.loads(src.read_bytes())
    check(d['schema']=='Xi15-v1' and d['tag']==tag and d['eta']==.1 and d['seed']==1501 and d['draws']==32,'settings')
    if (path.parent/'xi15.py').exists():
        check(hashlib.sha256((path.parent/'xi15.py').read_bytes()).hexdigest()==d['source'],'source SHA')
    check(all(math.isfinite(x) for x in each(d)),'nonfinite measurement')
    n={'B':35,'Q':28}[tag]
    rows=d['rows']
    check(len(rows)==n*12 and {(r['j'],r['layer']) for r in rows}=={(j,i) for i in range(n)for j in range(12)},'coverage')
    check(all(r['model']==tag and r['scale']>0 for r in rows),'model or normalization')
    for r in rows:
        if tag=='B' and r['layer'] in (14,19,24,29,34):check(r['owner']==14,'B source')
        expected_g=1.75 if tag=='Q' or r['layer']%5==4 else 1.
        same(r['gain_V'],expected_g,'V multiplier')
        for stage in ('pre','cast','write',*r['post'],*(['postnorm_ideal']if d['rms']else [])):
            r0=stage_values(r,stage)
            L=r0['loss']
            same(r0['H'],L['exact'][1],'H')
            same(L['exact'][0],0.,'K exact')
            for pair,(a,b) in PAIRS.items():
                xi=(L[a][1]-L[b][1])-(L[a][0]-L[b][0])
                same(r0[pair]['xi'],xi,'reference-shift dot identity')
            if stage not in ('pre','cast','write','postnorm_ideal'):
                for idx in range(3):
                    for k,t in (('half',.5),('equal',d['paired_t'])):
                        e=(1-t)*L['raw'][idx]+t*L['full'][idx]-t*(1-t)*r0['temperature']['d2']
                        same(e,L[k][idx],'quadratic reconstruction')
        act=r['post']['actual']
        for pair in PAIRS:
            v=r['xi_gain'][pair]
            same(sum(v.values()),act[pair]['xi'],'gain accounting')
            same(v['unit_part'],r['gain_V']*r['post']['unit'][pair]['xi'],'unit term')
            same(v['extra_gain']+v['unit_part'],r['post']['ideal_decode'][pair]['xi'],'gain multiplier')
        for key in ACTIONS:
            m=r['mirror'][key]
            a=act['loss'][key][1];star=act['loss']['exact'][1]
            same(m[0]+m[1]+m[2],m[3],'actual decomposition')
            same(m[0]-m[1]+m[2],m[4],'mirror decomposition')
            same(m[3],star-a,'actual gain')
            same(-m[0],r['post']['original']['loss'][key][1],'pure K')
        for s in ('sign','perm_sign'):
            c=r['row_random'][s]
            for k,v in c.items():
                same(c['exact'][0]-v[0],v[2],'randomized gain')
                check(v[0]>=0 and v[1]>=0 and v[3]>=0,'row energy')
    groups={'early':(0,1),'late':range(2,28)} if tag=='Q' else {
            'early':(4,9,14),'first':(14,),'late':(19,24,29,34),'local':[i for i in range(n)if i%5!=4]}
    groups['all']=range(n)
    fields={}
    for label,indices in groups.items():
        sub=[r for r in rows if r['layer'] in indices]
        ss=d['summary'][label]
        check(ss['n']==len(sub),'stratum size')
        stages={}
        for stage,stats in ss['stages'].items():
            vals=[stage_values(r,stage) for r in sub]
            info={}
            for axis in PAIRS:
                x=[r[axis]['xi'] for r in vals]
                same(stats[axis]['mean'],fmean(x),'Xi mean')
                check(stats[axis]['pos']==sum(a>1e-10 for a in x),'positive')
                check(stats[axis]['neg']==sum(a< -1e-10 for a in x),'negative')
                pages=[fmean(y[axis]['xi'] for a,y in zip(sub,vals) if a['j']==j)for j in range(12)]
                for saved,observed in zip(stats[axis]['page_means'],pages):same(saved,observed)
                info[axis]=stat(pages)
            for key in ACTIONS:
                for i in range(3):same(stats['mean_loss'][key][i],fmean(v['loss'][key][i] for v in vals))
            def best(v,i):return min(range(3),key=lambda k:v['loss'][ACTIONS[k]][i])
            a=[best(v,1)-best(v,0) for v in vals]
            check(stats['choices']==dict(up=sum(t>0 for t in a),down=sum(t<0 for t in a),same=sum(t==0 for t in a)),'choice counts')
            stages[stage]=info
        # Single-stage diagnostics. No optimizer or new prediction is selected here.
        changed=sum((r['post']['actual']['sharp']['xi']>1e-10 and r['post']['unit']['sharp']['xi']< -1e-10)
                 or (r['post']['actual']['sharp']['xi']< -1e-10 and r['post']['unit']['sharp']['xi']>1e-10)for r in sub)
        xg={k:fmean(r['xi_gain']['sharp'][k]for r in sub)for k in ('unit_part','extra_gain','rounding')}
        fields[label]=dict(stages=stages,n=len(sub),unit_to_actual_flip=changed,gain_decomposition=xg)
    ref=0 if tag=='Q'else 1
    eq=d['summary']['all']['stages']['actual']['mean_loss']
    same(eq['equal'][ref],eq['full'][ref],'equal-point construction',1.e-8 if d['device']=='cuda'else 1.e-5)
    # The original paper's lower bounds are never used to infer unknown measurements.
    def harm(k,i):
        return sum(closer(r['post']['actual']['loss'][k][i],r['post']['actual']['loss']['exact'][i])for r in rows)
    h=dict(raw=harm('raw',1),full=harm('full',1),full_av=harm('full',2))
    if d['device']=='cuda':
        lower={'Q':(51,155,65),'B':(10,17,8)}[tag]
        check(all(g>=v for g,v in zip(h.values(),lower)),'published anchor bound check')
    return dict(status='verified',n_sites=len(rows),n_parents=12,rms=d['rms'],equal_step=d['paired_t'],
                original_target_harm=h,fields=fields)
def main():
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'public'
    print(json.dumps({t:audit(p,t)for t in 'BQ'},ensure_ascii=False,allow_nan=False,indent=1))
if __name__=='__main__':main()
