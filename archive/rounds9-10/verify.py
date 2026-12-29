"""Verify the R9 and R10 release export offline, using Python 3.9+ and the standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
M='R10/measurements/final/'

def checked(condition,msg):
    if not condition:
        raise ValueError(msg)

def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for buf in iter(lambda:stream.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()

def select(name,**query):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        return [row for row in csv.DictReader(f) if all(row[k]==v for k,v in query.items())]

def avg(data,col,n,value):
    checked(len(data)==n,('row count',n,len(data)))
    number=math.fsum(float(row[col]) for row in data)/n
    checked(abs(number-value)<0.00051,('mean',value,number))
    return number

def main():
    rows=json.loads((HERE/'inventory.json').read_bytes())
    checked(len(rows)==len(set(x['path'] for x in rows)),'duplicate paths')
    for entry in rows:
        p=ROOT/entry['path']
        checked(p.resolve()==p and p.is_relative_to(ROOT) and p.is_file(),str(p))
        checked(p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],entry['path'])
    baseline=json.loads((ROOT/'R10/predictions.lock.json').read_bytes())
    checked(len(baseline['deploy'])==14,'condition count')
    seen=set();pairs=0
    for d in baseline['deploy']:
        root=ROOT/'R10'/d['folder']
        checked(root.is_relative_to(ROOT/'R10'/'results') and root.resolve()==root,'bad lock path')
        checked(d['folder']not in seen,'duplicate condition')
        seen.add(d['folder'])
        for filename,expected in [('predictions.lock.json','digest'),('pool.lock.json','pool_sha')]:
            checked(sha(root/filename)==d[expected],str(root/filename))
        plan=json.loads((root/'predictions.lock.json').read_bytes())['plan']
        other=json.loads((root/'pool.lock.json').read_bytes())
        checked(other['local_sha']==d['digest'],'broken link between locks')
        checked(len(plan['pairs'])==12 and all(not p['old_pair'] for p in plan['pairs']),d['folder'])
        pairs+=len(plan['pairs'])
    a=avg(select('R9/cross_tables/diffs.csv',metric='U',mode='only',group='all',term='interaction'),'value',24,18.061)
    b=avg(select('R9/factor_tables/parent.csv',group='all',rate='1.25',metric='U',term='substitution'),'value',24,18.053)
    I=avg(select(M+'native/effects.csv',rate='1.25',panel='DEV',group='ALL',metric='U',implementation='native',contrast='I'),'mean',1,17.419)
    H=[avg(select(M+'native/effects.csv',rate='1.25',panel='DEV',group='BE',metric='U',implementation=mode,contrast='H'),'mean',1,expected)for mode,expected in [('residual',18.330),('nshift',20.996)]]
    v=select(M+'transfer/b2_parents.csv',tag='Gemma4models',codec='rot',rate='1.25',group='DEV',contrast='CF_L')
    checked(len(set(row['parent'] for row in v))==48,'incorrect parent count')
    L=avg(v,'U',48,.819)
    p=select(M+'predict/b3_pairs.csv',codec='rot',rate='1.25',group='DEV',metric='mse')
    pu=avg([u for u in p if u['tag']in ('B','E','N','M')],'alpha_minus_U',48,0)
    q=avg(select(M+'recheck/Q_switch_parents.csv'),'U',48,.952)
    verdict=json.loads((ROOT/'R10/verdict.json').read_bytes())
    checked(verdict['verdict']=='GO_MECHANISM' and not verdict['blind_inference'],'verdict differs')
    print(f"OK: {len(rows)} artifacts, {len(seen)} prediction/pool lock pairs, {pairs} exchanges.")
    print(f"R9: local interaction {a:.3f}, allocation interaction {b:.3f}")
    print(f"R10: I={I:.3f}, H={H[0]:.3f}/{H[1]:.3f}, L={L:.3f}, P_U={pu:.3f}, Qwen switch={q:.3f}")

if __name__=='__main__':
    main()