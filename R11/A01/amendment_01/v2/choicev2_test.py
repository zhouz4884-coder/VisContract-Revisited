"""CPU regression tests. Synthetic task rows only, no scoring, no inference."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import numpy as np
import choicev2 as v

def fixture():
    # Only frozen CAL predictions, static layout metadata and allowlist schema are read.
    approved,choices,expected,files=v.prediction_inputs()
    fake=[dict(j=j,parent='mock_parent_%02d'%j,group='DEV2'if j<24 else'DEV1')for j in range(48)]
    assert len(approved['dev'])==48
    data={'parents':[r['parent']for r in fake],'units':{}}
    for n,cell in enumerate(v.CELLS):
        p=json.loads((v.RUN/'layouts'/cell/'plan.json').read_text('utf8'))
        u={k:p[k]for k in ['groups','tag','codec','layouts','width','glob']}
        u.update(pred=expected[cell],valid=True,controls=True,override={'A150':n%2==0,'A22':n%2==1},U={},single={},bytes={})
        for panel in v.PANELS:
            h=panel+'_H';u['bytes'][h]=[1100]*48
            high={'0':[87.]*48,'C':[87.]*48}
            u['U'][h]=u['single'][h]=high
            for j in range(len(u['groups'])):
                lab=panel+'_K'+str(j);u['bytes'][lab]=[1000]*48
                raw=(np.arange(48)+j*3+n*5)%80+10
                cal=np.clip(raw+(j%3-1)*15+4,0,100)
                if cell=='B_rot'and panel=='A150':raw=cal=np.ones(48)*57
                if cell=='Q_rtn'and panel=='A150':
                    raw=cal=np.repeat([100*(j%2),100*(1-j%2)],24)
                live={'0':raw.tolist(),'C':cal.tolist()}
                dummy={'0':[17.]*48,'C':[23.]*48}
                u['U'][lab],u['single'][lab]=(dummy,live)if u['override'][panel]else(live,dummy)
        data['units'][cell]=u
    return data,choices,{'dev':fake},files

def test_cases():
    start=time.monotonic()
    d,z,w,files=fixture()
    parents=v.verify_sources(d,z,w)
    tc=[]
    def try_bad(key,fn):
        try:fn()
        except (ValueError,AssertionError,KeyError,TypeError):tc.append(key);return
        raise AssertionError(key+' accepted invalid data')
    def passed(key,condition):
        if not condition:raise AssertionError(key)
        tc.append(key)
    passed('all_locked_conditions',len(d['units'])==8 and sum(len(x['groups'])for x in d['units'].values())==36)
    t=deepcopy(d);t['parents'][0],t['parents'][1]=t['parents'][1],t['parents'][0]
    try_bad('guard_parent_order',lambda:v.verify_sources(t,z,w))
    t=deepcopy(d);t['units']['Q_rtn']['bytes']['A22_K5'][23]+=1
    try_bad('guard_fee',lambda:v.verify_sources(t,z,w))
    t=deepcopy(d);t['units']['B_rot']['layouts']['A150_K0'][9][0]=1
    try_bad('guard_layout',lambda:v.verify_sources(t,z,w))
    t=deepcopy(d);t['units']['M_rot']['groups'][0][0]=11
    try_bad('guard_group',lambda:v.verify_sources(t,z,w))
    t=deepcopy(d);b=t['units']['B_rot'];b['single']['A150_K1']['C'][3]=None
    try_bad('guard_complete_single_no_backfill',lambda:v.aligned(b,'A150'))
    t=deepcopy(d);b=t['units']['B_rot'];b['single']['A150_H']['C'][3]=41.
    try_bad('guard_high',lambda:v.aligned(b,'A150'))
    x=deepcopy(z['cells']['B_rot']['panels']['A150']['F']);x['opposite']=[[1,2]]
    try_bad('guard_frozen_pair',lambda:v.verified_choice(x,d['units']['B_rot'],'A150','F'))
    passed('single_resolved',np.all(v.aligned(d['units']['B_rot'],'A150')[0]==57))
    passed('batch_resolved',v.aligned(d['units']['B_rot'],'A22')[3]=='batch')
    passed('eps_and_tie_weight',np.array_equal(v.choose([0,1.e-10,1.0000001e-10]),[.5,.5,0]))
    t0=v.draws(48);x=np.arange(48.)/3
    q=np.quantile(x[t0].mean(1),[.025,.975])
    r=v.summaries([({'metric':'x'},x)])[0]
    v.close(q,[r['lo95'],r['hi95']])
    passed('paired_draws_50000',t0.shape==(50000,48)and r['nonzero']==47)
    tables,missing=v.compute(d,z,w,'MOCK_ONLY')
    for name,table in tables.items():
        v.text(table)
        if not table:raise AssertionError(name)
    passed('primary_row_count',len(tables['choice_by_parent.csv'])==2*2*8*48)
    passed('missing_prior_explicit',len(missing)==4 and all(r['predictor']=='prior'for r in missing))
    def find(table,**tags):
        a=[r for r in tables[table]if all(r.get(k)==val for k,val in tags.items())]
        if len(a)!=1:raise AssertionError((table,tags,len(a)))
        return a[0]
    flat=find('menu_stats.csv',unit='B_rot',panel='A150',sample='DEV',predictor='F')
    passed('all_flat_answers',flat['cal_on_cal_tau_b']is None and flat['cal_on_cal_accuracy']is None
        and flat['cal_on_cal_coverage']==0 and flat['spread_cal']==0 and flat['q95']==0)
    cancel=find('menu_stats.csv',unit='Q_rtn',panel='A150',sample='DEV',predictor='F')
    passed('static_not_page_best',cancel['spread_cal']==0 and cancel['mean_page_abs_gap_cal']>0
        and cancel['cal_max']==50 and cancel['cal_best_batches_agree']==False and cancel['q95']>0
        and cancel['cal_floor5']+cancel['cal_ceiling95']==48*7)
    def score(unit,metric,m='F'):
        return find('choicev2_summary.csv',unit=unit,panel='A150',sample='DEV',predictor=m,metric=metric)
    for m in v.METHODS:
        for metric in ('G_move','UC_wc','opposite_deltaC','opposite_R_diff'):
            alt=(score('Q_rot',metric,m)['mean']+score('Q_rtn',metric,m)['mean']+
                 (score('B_rtn',metric,m)['mean']+score('M_rtn',metric,m)['mean'])/2)/3
            v.close(score('X',metric,m)['mean'],alt)
    passed('X_weight_and_missing',score('X','vs_prior')['mean']is None and score('X','vs_prior')['missing_cells']==['Q_rot','Q_rtn'])
    passed('no_pair_zero_vs_unidentified',score('B_rot','opposite_deltaC')['mean']==0
        and score('B_rot','strict_pairs_deltaC')['mean']is None)
    passed('no_switch_zero',score('B_rot','G_move')['mean']==0)
    for row in tables['choice_by_parent.csv']:
        v.close(row['total'],row['G_move']+row['fixed'])
        v.close(row['G_move']-row['G_before'],row['R_change'])
    passed('original_single_not_pooled',all(r['U0_w0']==57 for r in tables['choice_by_parent.csv']if r['unit']=='B_rot'and r['panel']=='A150'))
    # Isolate original reverse pairs, prediction flips, and successful answer flips.
    def paircase(p0,pc,a,b):
        raw=np.repeat(np.asarray(a,float)[:,None],48,axis=1)
        cal=np.repeat(np.asarray(b,float)[:,None],48,axis=1)
        c=v.cc.supplement(p0,pc,raw,cal,ids=['alpha','beta'],parent_ids=parents)
        c.update(p0=np.asarray(p0),pc=np.asarray(pc),opposite=np.asarray([[0,1]]),r=np.asarray(p0)-np.asarray(pc))
        rows=[];docs=[];scores={}
        v.pair_rows({},c,['alpha','beta'],raw,cal,np.full(48,89.),parents,rows,docs,scores)
        return c,[r for r in rows if r.get('metric')=='deltaC'and r['sample']=='DEV']
    c,rows=paircase([2,3],[1,3],[70,68],[80,72])
    passed('reverse_not_strict',len(rows)==1 and rows[0]['R_diff']==6 and rows[0]['P_diff']==8
        and not rows[0]['both_pre_post_positive']and c['move'].mean()==0)
    c,rows=paircase([2,1],[1,2],[62,70],[82,71])
    passed('strict_signed_pair',len(rows)==2 and rows[1]['group_i']=='alpha'and rows[1]['both_pre_post_positive']
        and c['move'].mean()==11 and c['before'].mean()==-8 and c['fixed'].mean()==1)
    c,rows=paircase([2,1],[1,2],[70,68],[60,72])
    passed('negative_product_trap',rows[1]['sign_pre']==rows[1]['sign_post']==-1 and rows[1]['counterexample'])
    c,rows=paircase([2,1],[1,2],[70,68],[80,72])
    passed('already_better',not rows[1]['both_pre_post_positive']and c['before'].mean()==2 and c['move'].mean()==8)
    # Explicit positive and negative components must remain visible with a zero mean.
    s={};decs={};weights={'temp':{'a':.5,'b':.5}}
    for cell,value in [('a',10.),('b',-10.)]:
        key=cell,'A150','D';s[key]={'G_move':np.full(48,value),'G_before':np.zeros(48)}
        decs[key]=np.array([1,0]),np.array([0,1])
    mix=[r for r in v.switch_audit(s,decs,weights)if r['status']=='OK'][0]
    passed('cancellation_not_same',mix['weighted_same']==0 and mix['weighted_net']==0 and mix['weighted_cancellation']==5)
    fake={'D':dict(p0=np.array([-1.,2.]),pc=np.array([.2,1.]),wc=np.array([1.,0.]),w0=np.array([1.,0.])),
          'F':dict(pc=np.array([3.,1.]),wc=np.array([0.,1.]))}
    spec={'mix':dict(available=True,p0=[-1.,2.],pc=[-1.5,1.],w0=[1.,0.],wc=[1.,0.],e0=[2.,2.],ec=[3.,1.],
                     rho=[1.5,.5],energy=[4.,4.])}
    rows=[];scores={};u=np.ones((2,48))*50
    v.hybrid({},spec,fake,u,u,1.,['x','y'],parents,rows,scores)
    passed('rho_gt_one_negative_and_flip',rows[0]['strict_sign_counterexample']and rows[0]['rho_gt_one']
        and rows[0]['pc_mix']==-1.5 and np.all(scores['hybrid_D0_minus_mix']==0))
    rows=[]
    v.hybrid({},dict(mix=dict(available=False,reason='missing E0')),fake,u,u,1.,['x','y'],parents,rows,{})
    passed('missing_hybrid',len(rows)==1 and rows[0]['status']=='UNAVAILABLE'and rows[0]['reason']=='missing E0')
    return dict(status='PASS',task_values='entirely synthetic',read_dev_scores=False,read_labels=False,
                inference=False,artifacts_written='selftest receipt only',n_tests=len(tc),tests=tc,files=files,
                script=v.sha((v.V2/'choicev2.py').read_bytes()),test=v.sha(Path(__file__).read_bytes()),
                rows={k:len(t)for k,t in tables.items()},seed=v.SEED,paired_draws_shape=t0.shape,
                elapsed_seconds=time.monotonic()-start,completed_utc=v.now())
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions disabled')
    p=argparse.ArgumentParser();p.add_argument('--save',action='store_true');args=p.parse_args()
    v.cc.smoke();record=test_cases()
    if args.save:
        with (v.V2/'choicev2_selftest.json').open('x',encoding='utf8')as f:f.write(v.text(record)+'\n')
    print(record['status'],record['n_tests'],record['rows'],record['elapsed_seconds'])
