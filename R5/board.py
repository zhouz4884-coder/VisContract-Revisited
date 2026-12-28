"""Aggregate only completed experiments. Keep each model-task cell separate."""
from pathlib import Path
import sys,json,pandas as pd,numpy as np
from probe_summary import P,R,ci
import choose,rules
order='Q3ILPHG'
fullnames={'Q':'Qwen2.5-VL-7B','3':'Qwen3-VL-4B','I':'InternVL3-8B','L':'LLaVA-NeXT-Vicuna-7B','P':'PaliGemma-3B-mix-448','G':'Gemma-3-4B-IT','H':'InternVL2-4B (Phi-3)'}
def obj(name):return json.loads((R/(name+'.json')).read_bytes())
def ok(name):return (R/(name+'.json')).exists()
def dump(rows,nm):
    if rows:
        pd.DataFrame(rows).to_csv(R/(nm+'.csv'),index=False)
def cij(c,key,v):
    for u,y in zip(('', '_low','_high'),v):c[key+u]=y
def table():
    cal=[];probes=[];gen=[];med=[];qv=[];cover=[]
    for tag in order:
        name=fullnames[tag]
        if not ok('Cal'+tag):continue
        x=obj('Cal'+tag)
        rule=choose.choose(x['items']);g=x['env']['G'];w=rules.allocation(rule)
        val=dict(model=name,tag=tag,layers=x['env']['L'],width=x['env']['block'],heads=x['env']['HQ'],kv=x['env']['HK'],
            max_pair=' '.join(map(str,rule['pairs']['proposed'])),last=' '.join(map(str,rule['pairs']['tail'])),loo=rule['loo'].count(rule['pairs']['proposed']),
            n=len(rule['loo']),cost=2*g+2,k=w['k'],tau=w['tau'])
        for k,z in w['policies'].items():val[k]=' '.join(map(str,z))
        cal.append(val)
        if ok('Probe'+tag):
            z=obj('Probe'+tag)
            for task,group in z['sets'].items():
                b=group['targets']['proposed']
                v=dict(model=name,tag=tag,task=task,n=group['n'],proposed=val['max_pair'],last=val['last'],npositive=b['hi_E_wins'],same=group['first_native_same'],teacher_stable=group['teacher_stable'])
                for k in ('hi_E','hi_F','hi_C','lo_E','matched','hi_margin','hi_sumsolo','hi_joint','hi_pure','hi_direction'):
                    cij(v,k,b[k])
                for k,other in group['targets'].items():
                    v['E_'+k]=other['hi_E'][0];v['M_'+k]=other['matched'][0]
                    if k!='proposed':cij(v,'excess_vs_'+k,other['proposed_minus_hi_E'])
                probes.append(v)
        for run in ['Task'+tag,'Chart'+tag]:
            if not ok(run+'_summary'):continue
            x=obj(run+'_summary');g=pd.read_csv(R/(run+'_KVs.csv'))
            for task,u in x['subsets'].items():
                v=dict(model=name,tag=tag,task=task,n=u['questions'],images=u['images'],**u['scores'])
                for k,z in u['ci'].items():cij(v,k,z)
                v.update(native_generated=u['generated_matches'][0],native_n=u['generated_matches'][1],native_first=u['native_first'],teacher=u['teacher_match'],strict=u['pred_strict'],strict_id=u['pred_strict_ids'],truncated=u['trunc']['bf'])
                gen.append(v)
                h=g[g.dataset==task]
                if len(h)==0:continue
                kv=dict(model=name,tag=tag,task=task,effective_row_median=h.effective.median(),alpha=h.alpha.mean(),
                 fraction_switch=h.switch.mean(),normsafe=h.normsafe.mean(),rangesafe=h.rangesafe.mean(),violations=h.violations.sum(),
                 kerr_avg=h.kerr.mean(),verr_avg=h.verr.mean(),kerr_mid=h.kerr.median(),verr_mid=h.verr.median(),
                 vdiag_avg=h.vdiag.mean(),tv=h.tv.mean())
                qv.append(kv)
        if ok('Patch'+tag+'_summary'):
            for task,summary in obj('Patch'+tag+'_summary')['subsets'].items():
                v=dict(model=name,tag=tag,task=task)
                for k,z in summary.items():cij(v,k,z)
                med.append(v)
        if ok('Cover'+tag+'_summary'):
            for task,summary in obj('Cover'+tag+'_summary')['out'].items():
                v=dict(model=name,tag=tag,task=task)
                for k,z in summary.items():
                    if isinstance(z,list):cij(v,k,z)
                    else:v[k]=z
                cover.append(v)
    for rows,path in zip([cal,probes,gen,med,qv,cover],['calibration','predict','actual','paths','quantization','coverage']):
        dump(rows,path)
        print(path,len(rows))
if __name__=='__main__':table()
