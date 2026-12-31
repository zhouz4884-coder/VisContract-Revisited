"""Independent read-only check of P1 counts from anonymized joined records."""
import csv,json,sys,math,hashlib,statistics
from pathlib import Path
from collections import defaultdict, Counter
from itertools import product
D=Path(__file__).resolve().parent
def records(n):
    with (D/n).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def main():
    assert __debug__
    manifest=json.loads((D/'public_files.json').read_text(encoding='utf-8'))
    for k,h in manifest['sha256'].items():
        assert Path(k).name==k and k!='private'
        assert hashlib.sha256((D/k).read_bytes()).hexdigest()==h
    lab={r['blind_id']:r for r in records('blind_labels.csv')}
    sup={r['blind_id']:r for r in records('corroboration.csv')}
    paired=records('paired.csv')
    assert len(lab)==len(sup)==441 and len(paired)==1920
    assert sum(x['reviewed']=='1' for x in lab.values())==92
    assert sum(x['reviewed']=='1' and x['secondary']==x['primary'] for x in lab.values())==88
    assert sum(x['secondary']==x['primary'] for x in lab.values())==424
    assert sum(x['comp']=='1' for x in lab.values())==0
    sets=defaultdict(dict); pages=defaultdict(list); sheet=defaultdict(list)
    for x in paired:
        key=x['model'],int(x['j']),x['turn']
        tag=x['arm'];b=x['blind_id']
        assert tag not in sets[key]
        sets[key][tag]=dict(x,**{k:v for k,v in lab[b].items() if k!='blind_id'},proxy=int(sup[b]['stable_proxy']))
        pages[key[:2]+(tag,)].append(float(x['anls']))
        if float(x['anls'])<100:sheet[tag].append(b)
    assert all(len(x)==4 for x in sets.values()) and len(sets)==480
    assert all(len(x)==2 for x in pages.values()) and len(pages)==960
    U={k:min(v) for k,v in pages.items()}
    fq=[]
    for arm in ['12','LLH','21','22']:
        x=sheet[arm];pairs=[(p['12'],p[arm]) for p in sets.values()]
        fq.append([len(x),sum(lab[b]['target_hit']=='1' for b in x)]+
                  [sum(int(sup[b][k])>0 for b in x) for k in ('target_visible','target_unique','both','same_form','aligned','stable_proxy')]+
                  [sum(int(sup[b]['stable_proxy']) for b in x if lab[b]['primary']=='visible_other')])
        counters=[sum(l['correct']=='0' and r['correct']=='1' for l,r in pairs),
                  sum(l['correct']=='1' and r['correct']=='0' for l,r in pairs),
                  sum(l['proxy'] and r['correct']=='1' for l,r in pairs),
                  sum(r['proxy'] and l['correct']=='1' for l,r in pairs),
                  sum(r['history_changed']=='1' for _,r in pairs),
                  sum(r['history_changed']=='1' and r['normalized_changed']=='1' for _,r in pairs),
                  sum(r['turn']=='2' and r['history_changed']=='0' and r['normalized_changed']=='1' for _,r in pairs)]
        assert counters=={'12':[0]*7,'LLH':[43,11,2,3,47,15,34],'21':[58,21,2,2,72,24,37],'22':[63,17,3,2,66,22,35]}[arm]
    assert fq==[[154,8,98,82,22,12,10,7,3],[122,4,70,58,19,11,9,8,5],[117,3,67,58,15,10,9,8,3],[108,4,66,55,12,9,6,6,3]]
    for cond in records('pages.csv'):
        m,j,a=cond['model'],int(cond['j']),cond['arm']
        assert U[m,j,a]==float(cond['u'])
    for m,a in product('BENMQ',['12','LLH','21','22']):
        vals=[U[m,j,a]-U[m,j,'12'] for j in range(48)]
        if a=='LLH':assert round(statistics.mean(vals),2)==dict(B=11.03,E=7.88,N=1.79,M=-0.62,Q=11.31)[m]
        if m=='Q' and a=='21':assert round(statistics.mean(vals),2)==13.16
    print('P1 check OK. Raw-free independent replay, 96 questions, 441 labels, 92 reviews, 960 paired pages, 1920 outputs.')
if __name__=='__main__':main()

