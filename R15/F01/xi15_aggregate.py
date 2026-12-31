"""R15 fixed-state diagnostics from anonymized CAL records only.
Run python -B xi15_aggregate.py [public] [--write] from R15/F01.
With no --write, validates the pre-existing summary but never changes it.
"""
from pathlib import Path
import argparse, json, math, hashlib
from statistics import fmean, median
from xi15_check import audit, stage_values, check, same

EPS=1e-8
HIST=1e-10
STAGES=('pre','actual','unit','ideal_decode','amplify_original','original','cast','write')
def region(tag):
    if tag=='Q':
        return {'all':list(range(28)), 'early':[0,1],'rest':list(range(2,28))}
    return {'all':list(range(35)), 'global':[4,9,14,19,24,29,34], 'local':[i for i in range(35) if i%5!=4],
            'first':[14], 'later':[19,24,29,34], 'owner14':[14,19,24,29,34]}

def sgn(x,eps=EPS):
    return (x>eps)-(x< -eps)

def summary(rows,x,eps=EPS):
    d=[x(row) for row in rows]
    def group(k):
        v={}
        for r,score in zip(rows,d):
            v.setdefault(r[k],[]).append(score)
        return {k:fmean(s) for k,s in v.items()}
    pages=group('j'); layers=group('layer'); sources=group('owner')
    peak=max(layers,key=lambda k:abs(layers[k]))
    abs_tot=sum(map(abs,layers.values()))
    def leave(labels):
        if len({r[labels] for r in rows})==1:return None
        by=[fmean(v for r,v in zip(rows,d) if r[labels]!=i) for i in {r[labels]for r in rows}]
        return [min(by),max(by)]
    def omit(k):return (sum(d)-layers[k]*12)/(len(d)-12) if len(d)>12 else None
    raw={i:fmean(v*r['scale'] for r,v in zip(rows,d)if r['layer']==i) for i in layers}
    rawpeak=max(raw,key=lambda k:abs(raw[k]))
    return dict(n=len(d),pos=sum(sgn(v,eps)>0 for v in d),neg=sum(sgn(v,eps)<0 for v in d),
                mean=fmean(d),median=median(d),mean_abs=fmean(map(abs,d)),minimum=min(d),maximum=max(d),
                parent_pos=sum(sgn(v,eps)>0 for v in pages.values()),parent_neg=sum(sgn(v,eps)<0 for v in pages.values()),
                avg_by_parent=list(pages.values()),drop_parent=leave('j'),layer_pos=sum(sgn(v,eps)>0 for v in layers.values()),
                layer_neg=sum(sgn(v,eps)<0 for v in layers.values()),drop_layer=leave('layer') if len(layers)>1 else None,
                largest_abs_layer=peak,omit_peak=omit(peak),abs_layer_share=abs(layers[peak])/abs_tot if abs_tot>0 else None,
                n_sources=len(sources),source_equal=fmean(sources.values()),drop_source=leave('owner') if len(sources)>1 else None,
                raw_weighted=fmean(v*r['scale']for v,r in zip(d,rows)),
                raw_abs_peak=rawpeak,raw_omit_peak=fmean(v for k,v in raw.items()if k!=rawpeak) if len(raw)>1 else None)

def calc(rows,kind):
    def d(r):return stage_values(r,kind)
    def loss(r,k,i):return d(r)['loss'][k][i]
    def shift(r):return d(r)['sharp']['xi']
    def sharp(r,i):return loss(r,'lo',i)-loss(r,'hi',i)
    change=sum(sgn(sharp(r,0))*sgn(sharp(r,1))==-1 for r in rows)
    cos=[d(r)['sharp']['cos']for r in rows if d(r)['sharp']['cos'] is not None]
    a=dict(xi=summary(rows,shift,HIST),fitted_xi=summary(rows,lambda r:d(r)['temperature']['xi'],HIST),
           xi_mean_cos=fmean(cos) if cos else None,cos_support=len(cos),
           axis_flip_count=change,xi_count_1e7=[sum(sgn(shift(r),1e-7)==v for r in rows)for v in (-1,0,1)])
    for name,idx in [('K',0),('J',1),('AV',2)]:
        a['sharp_preference_'+name]=summary(rows,lambda r:sharp(r,idx))
        if kind in ('actual','unit','amplify_original','ideal_decode','write'):
            a['equal_to_full_'+name]=summary(rows,lambda r:loss(r,'equal',idx)-loss(r,'full',idx))
            a['half_to_full_'+name]=summary(rows,lambda r:loss(r,'half',idx)-loss(r,'full',idx))
            a['exact_minus_full_'+name]=summary(rows,lambda r:loss(r,'exact',idx)-loss(r,'full',idx))
            a['exact_minus_raw_'+name]=summary(rows,lambda r:loss(r,'exact',idx)-loss(r,'raw',idx))
    if kind in ('actual','unit','amplify_original','ideal_decode','write'):
        a['means']={k:[fmean(loss(r,k,idx) for r in rows) for idx in range(3)]for k in d(rows[0])['loss']}
    return a

def decomp(rows):
    details={}
    for a,b in [('exact','raw'),('exact','full'),('lo','hi'),('half','full')]:
        # Per-site positive value favors b over a at J. mirror[alt] is J(exact)-J(alt).
        parts=[fmean(r['mirror'][b][i]-r['mirror'][a][i] for r in rows)for i in range(5)]
        same(parts[3],sum(parts[:3]))
        same(parts[4],parts[0]-parts[1]+parts[2])
        raw={}
        for k in ('sign','perm_sign'):
            # paired differences within the same synthetic sign sample.
            raw[k]=fmean(r['row_random'][k][b][2]-r['row_random'][k][a][2] for r in rows)
        details[a+'_to_'+b]=dict(pure=parts[0],odd=parts[1],even=parts[2],actual=parts[3],mirror=parts[4],
                sign_control_even=raw['sign'],permute_sign_control_even=raw['perm_sign'],
                split_position_residual=parts[2]-raw['sign'])
    return details

def one(p,tag):
    path=p/('xi_'+tag+'.json')
    out=audit(p,tag)
    d=json.loads(path.read_bytes())
    rows=d['rows']
    check([r['j']for r in rows]==sorted(r['j']for r in rows),'page order')
    groups={}
    for name,indices in region(tag).items():
        g=[r for r in rows if r['layer'] in indices]
        x={k:calc(g,k) for k in STAGES}
        if tag=='B':
            x['postnorm_ideal']=calc(g,'postnorm_ideal')
        v=dict(stages=x,energy=decomp(g),
           n_parents=len({r['j']for r in g}),layers=indices,total_heads=sum(r['n_heads'] for r in g),
           beta_mean=fmean(r['beta_mean']for r in g),above_one=sum(r['beta_above_one']for r in g),
           gain={k:fmean(r['xi_gain']['sharp'][k]for r in g)for k in ('unit_part','extra_gain','rounding')})
        same(x['actual']['xi']['mean'],sum(v['gain'].values()))
        same(x['actual']['sharp_preference_J']['mean'],v['energy']['lo_to_hi']['actual'])
        same(x['actual']['exact_minus_full_J']['mean'],v['energy']['exact_to_full']['actual'])
        same(x['actual']['half_to_full_J']['mean'],v['energy']['half_to_full']['actual'])
        if all(r['gain_V']==1.75 for r in g):
            v['retrospective_roots']={}
            for cmp in ('sharp_preference_J','half_to_full_J','exact_minus_full_J','half_to_full_AV'):
                m=x['unit'][cmp]['mean'];e=x['ideal_decode'][cmp]['mean']
                v['retrospective_roots'][cmp]=1+.75*m/(m-e/1.75) if m*e<0 else None
        groups[name]=v
    return dict(tag=tag,checked=out['status'],sha=hashlib.sha256(path.read_bytes()).hexdigest(),groups=groups,
                eta=d['eta'],paired_t=d['paired_t'],max_old_abs_error=d['max_old_abs_error'],
                max_reference_error=d['max_reference_error'],rms=d['rms'])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',nargs='?',type=Path,default=Path(__file__).resolve().parent/'public')
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    result={tag:one(args.folder,tag)for tag in 'BQ'}
    target=Path(__file__).resolve().parent/'xi15_summary.json'
    if args.write:
        with target.open('x',encoding='utf8',newline='\n')as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if target.exists():
        def match(x,y):
            if isinstance(x,float):same(x,y,tol=1e-10)
            elif isinstance(x,list):
                check(len(x)==len(y),'list length')
                for u,v in zip(x,y):match(u,v)
            elif isinstance(x,dict):
                check(set(x)==set(y),'fields')
                for k,v in x.items():match(v,y[k])
            else:check(x==y,'different field')
        match(result,json.loads(target.read_bytes()))
        print('Summary and original CAL arithmetic verified.')
    for tag,subset in [('Q','all'),('B','global'),('B','local'),('B','all')]:
        s=result[tag]['groups'][subset]['stages']
        print(tag,subset,'n',s['actual']['xi']['n'],'negative_xi',s['actual']['xi']['neg'],
              'positive_at_unit',s['unit']['xi']['pos'],'flips',s['actual']['axis_flip_count'],
              'full_beats_exact_J',s['actual']['exact_minus_full_J']['pos'])
if __name__=='__main__':main()
