"""R11 negative-exit regression tests. No source lock reads, model calls or actual answers."""
import hashlib
import json
from pathlib import Path
import numpy as np
import second11b as q

ORIGINAL='0fc7c64d58df8b2c1f24ef64cfbc19f9426dba589318fd7d8543007465d62cb9'
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flat(x):return np.repeat(float(x),48)

def case(*,amounts=None,omitted=(),overall=True,positive_H=True,boundary=False,reverse=2,hi=None):
    z={str(n):0. for n in range(1,13)}
    if amounts is not None:z.update({str(k):v for k,v in amounts.items()})
    hi=hi or {}
    primary={k:dict(available=int(k)not in omitted,technical_valid=int(k)not in omitted,
                    mean=float(x),robust=x>0,adjusted=[float(x),float(hi.get(int(k),x))])for k,x in z.items()}
    fields={'I':float(z['1']),'gain12':3.,'distance_shift':2.,'distance_residual':2.,
            'T_R':10.,'T_P':11.,'H_residual':4.,'H_shift':4.,
            'C_minus_negative':2.,'chosen_minus_mean':3.}
    vals={tag:{k:flat(x)for k,x in fields.items()}for tag in q.CELLS}
    flags={tag:{k:True for k in fields}for tag in q.CELLS}
    for name in q.ROUTES:
        flags['Q_rot']['H_'+name]=positive_H
    cover={tag:{'A150':{'reverse':[(0,1)]if i<reverse else []}}for i,tag in enumerate(q.X)}
    return q.gate(primary,vals,flags,overall,cover,boundary)

def through_frame(local,external,missing_H=False):
    parents=['mock-parent-%02d'%i for i in range(48)]
    units={};pins={}
    for tag in q.CELLS:
        n=q.LENS[tag[0]]
        u={'12':{'0':flat(50),'IP':flat(70)},'21':{'0':flat(70),'IP':flat(90)}}
        for rule in q.ROUTES:
            for layout,values in [('12',[50,70,55,70]),('21',[70,90,75,90])]:
                for item,x in zip(['00','10','01','11'],values):u[layout][rule+item]=flat(x)
        if tag in q.G and local or tag=='Q_rot'and external:
            u['21']['IP']=flat(75)
            for rule in q.ROUTES:
                u['21'][rule+'11']=flat(75);u['21'][rule+'10']=flat(75)
        pins[tag]={'pred':{}}
        for panel in ['A150','A22']:
            pins[tag]['pred'][panel]={'main':{'R':list(range(n)),'P':list(range(n))}}
            u[panel+'_H']={'0':flat(73),'C':flat(73)}
            for i in range(n):
                u[panel+'_K'+str(i)]={'0':flat(68),'C':flat(68),'-C':flat(68)}
                if panel=='A22':u[panel+'_V'+str(i)]={'0':flat(70),'C':flat(70)}
        units[tag]={'U':u,'valid':True,'controls':True,'closed':{'12':True,'21':True}}
    if missing_H:
        units['B_rot']['closed']['12']=False
    return q.frame({'parents':parents,'units':units},pins,full=False)

def tests():
    orig=ROOT/'second11.py'
    assert orig.resolve()==orig and digest(orig)==ORIGINAL
    s={n:10 for n in range(1,13)}
    checks=[]
    def add(name,v,wanted):
        assert v['verdict']==wanted,(name,v,wanted)
        checks.append(dict(name=name,actual=v['verdict'],expected=wanted,flags=v['flags'],
                           negative_review=v['negative_review']))
    empty=case()
    add('valid_null',empty,'NO_GO_STANDALONE')
    add('external_4_at_threshold',case(amounts={4:5}),'HOLD_SCOPED')
    add('external_4_below_threshold',case(amounts={4:4.999999}),'NO_GO_STANDALONE')
    add('external_6_at_threshold',case(amounts={6:2}),'HOLD_SCOPED')
    add('external_7_at_threshold',case(amounts={7:2}),'HOLD_SCOPED')
    add('external_8_at_threshold',case(amounts={8:2}),'HOLD_SCOPED')
    add('other_confirmed_boundary',case(boundary=True),'HOLD_SCOPED')
    irr=case(omitted=(2,3),overall=False,positive_H=False)
    add('known_F_rejection_unavailable_local_H',irr,'NO_GO_STANDALONE')
    assert not irr['negative_review']['all_complete'] and irr['negative_review']['eligible']
    assert irr['negative_review']['required']==[1,4,5,6,7,8,9,10,11,12]
    add('known_rejection_incomplete_nonprimary',case(overall=False),'NO_GO_STANDALONE')
    add('missing_required_negative_evidence',case(omitted=(6,),overall=False),'HOLD_SCOPED')
    add('NO_GO_upper_boundary_strict',case(hi={1:5,4:5}),'HOLD_SCOPED')
    add('NO_GO_second_clause',case(amounts={1:6},hi={1:6}),'NO_GO_STANDALONE')
    add('NO_GO_second_clause_upper_TP_at_1',case(amounts={1:6},hi={10:1}),'HOLD_SCOPED')
    add('H_missing_with_reachable_GO',case(amounts=s,omitted=(2,),overall=False),'TECHNICAL_BLOCK')
    add('missing_external_reachable_predictive',case(amounts=s,omitted=(6,),overall=False),'TECHNICAL_BLOCK')
    add('missing_external_not_needed_for_mechanism',case(amounts={1:5,2:8,3:8,4:5},omitted=(6,),overall=False),'GO_MECHANISM')
    add('prediction_coverage_two',case(amounts=s),'GO_PREDICTIVE')
    add('prediction_coverage_one',case(amounts=s,reverse=1),'GO_MECHANISM')
    add('predicted_E8_not_required',case(amounts={**s,8:0}),'GO_PREDICTIVE')
    add('Q_rotation_only',case(amounts={1:5,2:4,3:3,4:5}),'GO_MECHANISM')
    add('Q_rotation_only_unresolved',case(amounts={1:5,2:4,3:3,4:5},positive_H=False),'TECHNICAL_BLOCK')
    add('frame_null_incomplete_H',through_frame(False,False,True),'NO_GO_STANDALONE')
    add('frame_E4_rescues_negative',through_frame(False,True),'HOLD_SCOPED')
    add('frame_mechanism_Q',through_frame(True,True),'GO_MECHANISM')
    add('frame_needed_H_incomplete',through_frame(True,True,True),'TECHNICAL_BLOCK')
    assert digest(orig)==ORIGINAL
    return dict(status='PASS',kind='Synthetic only. No measurement, labels, external locks, or new sample.',
                count=len(checks),old_sha256=ORIGINAL,sha256=digest(ROOT/'second11b.py'),
                test_sha256=digest(Path(__file__)),cases=checks)

if __name__=='__main__':
    import sys
    z=tests()
    if '--save'in sys.argv[1:]:
        d=ROOT/'tests'
        assert d.resolve()==d and d.is_dir()
        with (d/'second11b_gate.json').open('x',encoding='utf-8')as f:
            json.dump(z,f,ensure_ascii=False,allow_nan=False,indent=1)
    print(z['status'],z['count'],z['sha256'],z['test_sha256'])