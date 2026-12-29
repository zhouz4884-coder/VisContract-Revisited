"""Construct the R9 layout digest allowlist once from EXPLICIT historical inputs.

This module never imports original experiments or searches for sample files.
Only the field-restricted layout manifest is needed for R10 operation.
"""
from pathlib import Path
from collections import defaultdict
import itertools
import json
import stat
import dp10 as d

OLD=d.ROOT.parent/'R9'
FILE=d.ROOT/'dp10_seen.json'
CODES='BENM'
# File names and fields are fixed before access; no directories are enumerated.
ALLOW={'cal0.json':None,'floors.json':None,'results/Forecast/env.json':'tables',
       'results/Qfixed/env.json':'layouts','results/Qequal/env.json':'layouts'}
for tag in CODES:
    for title in ('Factor','Cross'):
        ALLOW['results/'+title+tag+'/env.json']='plans'
for fee in (45,54):
    ALLOW[f'results/SearchB/c{fee}/pool.lock.json']=('pool','static')
    ALLOW[f'results/SearchB/c{fee}/next.lock.json']=('anchor','pool')


def field(source):
    if source not in ALLOW:raise ValueError('source is not on the fixed R9 layout whitelist')
    src=OLD/source
    for folder in list(src.parents)[::-1]:
        attr=folder.lstat()
        if not stat.S_ISDIR(attr.st_mode) or getattr(attr,'st_file_attributes',0)&1024:
            raise ValueError('non-directory or reparse path')
    rec=json.loads(d._read(src))
    cols=ALLOW[source]
    if cols is None:return rec
    if isinstance(cols,tuple):return {k:rec[k] for k in cols}
    return rec[cols]


def build():
    single={tag:defaultdict(set) for tag in CODES+'Q'}
    pairs={tag:defaultdict(set) for tag in single}
    evidence={}
    def get(source):
        record=field(source)
        evidence[source]=d.sha(d.canonical(record))
        return record
    def mark(tag,x,kind):
        key=d.h(x)
        single[tag][key].add(kind)
        return key
    def edge(tag,x,y,kind):
        a,b=mark(tag,x,kind),mark(tag,y,kind)
        if a!=b:pairs[tag][d.pair_id(a,b)].add(kind)
    cal=get('cal0.json')
    floors=get('floors.json')
    for tag in CODES:
        for cap,group in cal[tag].items():
            for x in group.values():mark(tag,x,'cal0')
        for cap,group in floors[tag].items():
            for name,x in group.items():
                mark(tag,x,'floor')
                if name!='floor_k':edge(tag,group['floor_k'],x,'floor_k/'+name)
            if 'loc_k' in group and 'loc_v' in group:
                edge(tag,group['loc_k'],group['loc_v'],'floor_local')
            edge(tag,cal[tag][cap]['joint_rate'],group['floor_k'],'J/F')
        factor=get('results/Factor'+tag+'/env.json')
        for cap in floors[tag]:
            edge(tag,factor[cap+'-old_ls'],factor[cap+'-floor_ls'],'Factor')
        for x in factor.values():mark(tag,x,'Factor')
        cross=get('results/Cross'+tag+'/env.json')
        unique={mark(tag,x,'Cross'):x for x in cross.values()}
        for x,y in itertools.combinations(unique.values(),2):edge(tag,x,y,'Cross')
    for name,cells in get('results/Forecast/env.json').items():
        for i,j in ((0,1),(2,3),(0,2),(1,3)):
            edge('B',cells[i],cells[j],'grid_'+name)
    for cap in (45,54):
        first=get(f'results/SearchB/c{cap}/pool.lock.json')
        nxt=get(f'results/SearchB/c{cap}/next.lock.json')
        for x in first['static'].values():mark('B',x,'SearchB_static')
        starting=first['pool'][0]
        for x in first['pool']:edge('B',starting,x,'SearchB_first')
        lookup={d.h(x):x for x in first['pool']}
        anchor=lookup[nxt['anchor']]
        for x in nxt['pool']:edge('B',anchor,x,'SearchB_recenter')
    for experiment in ('Qfixed','Qequal'):
        plans=get('results/'+experiment+'/env.json')
        parsed={}
        for key,row in plans.items():
            if not all(v in ('1','2','3','4','5','23','32') for v in row):continue
            parsed[key]=[[int(v[0]),int(v[-1])] for v in row]
            mark('Q',parsed[key],experiment)
        if experiment=='Qequal':
            for u,v in [('00','10'),('01','11'),('00','01'),('10','11')]:
                edge('Q',parsed['grid'+u],parsed['grid'+v],'Qequal')
    out={}
    for tag in single:
        out[tag]={'layouts':{k:sorted(v) for k,v in single[tag].items()},
                  'pairs':{k:sorted(v) for k,v in pairs[tag].items()}}
    return dict(inputs=evidence,seen=out,script=d.sha(d._read(d.ROOT/'dp10_seen.py')))


if __name__=='__main__':
    d._safe_dir(d.ROOT)
    z=build()
    if FILE.exists():assert json.loads(d._read(FILE))==z
    else:d._write(FILE,z)
    for tag,q in z['seen'].items():print(tag,len(q['layouts']),len(q['pairs']))
    print('sha256',d.sha(d._read(FILE)))

