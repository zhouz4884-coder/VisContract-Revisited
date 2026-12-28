"""Offline bounded-cost recommendation. Reads only gate derivatives and, optionally, four teacher losses.
This entry point neither searches subsets nor loads test labels. Accepts result directories or bundled JSON.
Examples: python -B recommend.py scores/G3cal.json scores/FC3.json
          python -B recommend.py scores/GradD.json
"""
from pathlib import Path
import sys,json
import numpy as np
from selector import indices,make,choose
def rows(f):
    p=Path(f)
    if p.is_dir():return [json.loads(x.read_bytes()) for x in sorted(p.glob('i*.json'))]
    return json.loads(p.read_bytes())['items']
def solve(file,cal=None):
    records=rows(file)
    assert len({o['qid'] for o in records})==len(records)
    k=records[0]['k']
    assert all(o['k']==k and abs(o['rho']-k/len(o['primary']['grad']))<1e-9 for o in records)
    stat=make([o['primary']['grad'] for o in records],k)
    pool=stat['candidates']
    meta=dict(blocks=stat['blocks'],pages=stat['pages'],k=k,raw=indices(stat['plain']),normalized=indices(stat['normalized']),
        prefix=indices(stat['manual']),candidates=[indices(c) for c in pool],mask_ids=pool,
        largest_gradient_share=stat['max_share'])
    if cal is None:
        meta.update(status='proposals_only',fiber_argument=','.join(map(str,pool)))
        return meta
    p=rows(cal)
    assert len(records)==len(p)
    for r,u in zip(records,p):
        assert u['duplicate'] and r['qid']==u['qid'] and u['history']==r['history']
        assert set(map(int,u['loss']))==set(pool)
    means={i:float(np.mean([u['loss'][str(i)] for u in p])) for i in pool}
    chosen=choose(stat,means)
    sensitivity=[]
    if len(p)>1:
        for u in p:
            subset={i:(len(p)*v-u['loss'][str(i)])/(len(p)-1) for i,v in means.items()}
            sensitivity.append(choose(stat,subset))
    # Sensitivity to removing a page with the candidate list held fixed. This is not nested cross-validation.
    stable=bool(sensitivity) and all(x==chosen for x in sensitivity)
    meta.update(status='conditional_winner' if stable else 'unstable_calibration',loss=means,
        candidate_winner=indices(chosen),winner_mask=chosen,fixed_pool_loo=sensitivity,
        manual_included=stat['manual'] in pool,robust_default=indices(chosen) if stable else indices(stat['manual']),
        default_is_posthoc_heuristic=True)
    return meta
if __name__=='__main__':print(json.dumps(solve(*sys.argv[1:]),ensure_ascii=False,indent=1))
