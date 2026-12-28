"""Descriptive check, means over two recorded positions in seven layers of one example."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
import csv,json
D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D/'proxy.csv').open()))
group=defaultdict(list)
for r in rows:
    g='stochastic4' if r['name'].startswith('random') else 'gate4' if r['name'].startswith('gate') else r['name']
    group[r['support'],g].append(r)
result={}
for (support,method),a in sorted(group.items()):
    stats=result.setdefault(support,{}).setdefault(method,{})
    for col in ['pre','post','mse','common','independent_term']:
        stats[col]=mean(float(r[col]) for r in a)
    stats['cross_terms']=stats['pre']-stats['independent_term']
    stats['fraction_changed_vs_minmax']=mean(int(r['changed_vs_minmax'])/int(r['numel']) for r in a)
    def pairs(rows):
        out=defaultdict(list)
        for r in rows:out[r['layer'],r['step']].append(float(r['post']))
        return {k:mean(v) for k,v in out.items()}
    base=pairs(group[support,'minmax'])
    cmp=pairs(a)
    assert len(cmp)==14 and set(cmp)==set(base)
    stats['wins_vs_minmax']=sum(cmp[k]<v for k,v in base.items())
    stats['post_ratio_median']=median(cmp[k]/v for k,v in base.items())
    stats['post_excluding_layer0']=mean(v for k,v in cmp.items() if k[0]!='0')
    print(support,method,*[round(v,7) for v in stats.values()])
(D/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
