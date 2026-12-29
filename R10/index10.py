"""Offline chronology of every prediction. Underlying locks, not this index, are the prereveal evidence."""
from offline10 import *
from datetime import datetime,timezone
import statb10,dp10
def asdate(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat() if not isinstance(t,str)else t
def run():
    pinned={}
    for k in 'BENM':
        f=S/('Cal'+k)/'cal.lock.json';z=rd(f)
        assert all(digest(f.parent/name)==h for name,h in z['digests'].items())
        pinned[k]=dict(utc=asdate(z['utc']),path=str(f.relative_to(P).as_posix()),sha=digest(f),choice=z['choice'],cuts=z['cuts'])
    drafts=[];defs=[]
    for name,cal,live,codec,tag in statb10.standard():
        d=S/cal
        parent=rd(d/'predictions.lock.json')
        for key,h in parent['local'].items():
            p=d/key;q=dp10.load(p);lock=dp10.read_local(p)
            assert digest(p/'predictions.lock.json')==h and q['protocol']==digest('protocol.lock.json')
            assert len(q['pairs'])==12 and not any(t['old_pair']for t in q['pairs'])
            assert asdate(lock['utc'])<=asdate(parent['time'])<=asdate(q['utc'])
            old=q['meta']['rules'][0];new=q['meta']['rules'][1]
            def compare(group):
                z=q['layouts']
                if group+'_'+old not in z:return None
                return sum(a!=b for a,b in zip(z[group+'_'+old],z[group+'_'+new]))
            v=dict(tag=tag,codec=codec,budget=key,folder=p.relative_to(P).as_posix(),pool_count=len(lock['plan']['pool']),
              pairs=len(q['pairs']),digest=h,local_time=asdate(lock['utc']),all_local_time=asdate(parent['time']),
              pool_time=q['utc'],pool_sha=digest(p/'pool.lock.json'),n_deploy=len(q['deploy']),CF_change=compare('CF'),CC_change=compare('CC'),pool_change=compare('POOL'))
            drafts.append(v)
            for g,z in lock['plan']['solutions'].items():
                row=dict(tag=tag,budget=key,codec=codec,condition=g,layout=dp10.h(z['layout']),gap=z.get('gap'),cost=z.get('score'),tie_flips=z.get('kfirst_changes'),translation=z.get('translation_same'))
                for drop,a in lock['plan']['folds'].get(g,{}).items():
                    row['drop'+drop]=a['changes'];row['receiver'+drop]=a['receiver_changes'];row['ways'+drop]=a['unique']
                defs.append(row)
    write('predictions.lock.json',dict(assembled=asdate(time.time()),kind='retrospective index of actual per-stage frozen records',phase='A+B only',
        protocol=digest('protocol.lock.json'),calibration=pinned,deploy=drafts))
    records(P/'layouts','locked',drafts);records(P/'layouts','solver',defs)
    print(len(drafts),sum(v['pairs']for v in drafts),sum(v['pool_count']for v in drafts))
if __name__=='__main__':run()