"""Explicit offline-only scoring after all declared runs. No blind sources."""
from offline10 import *
import statb10,dp10,aa10_repair_stats,qq10_stats,aa10_stats
def folders():
    return [r if r[1]!='RiskB' else ('B','RiskB','DeployB','rot','B') for r in statb10.standard()]
def validate():
    # Require every planned parent and every lock before reference access.
    locks={};frozen=rd('protocol.lock.json')
    assert all(digest(p)==s for p,s in frozen['sources'].items())
    for t in 'BENM':
        for stage in ('Second','Fix'):
            root=S/(stage+t)
            assert rd(root/'env.json')['lock']==digest('protocol.lock.json')
            assert all((root/f'i{i:04d}.json').is_file()for i in range(48))
        z=S/f'Cal{t}'/'cal.lock.json';locks[str(z.relative_to(P))]=digest(z)
        assert all(digest(z.parent/q)==v for q,v in rd(z)['digests'].items())
    for name,cal,live,codec,tag in folders():
        d=S/cal;v=S/live
        z=rd(d/'predictions.lock.json');assert z['protocol']==digest('protocol.lock.json')
        locks[str((d/'predictions.lock.json').relative_to(P))]=digest(d/'predictions.lock.json')
        for b,h in z['local'].items():
            q=d/b/'predictions.lock.json';r=d/b/'pool.lock.json'
            assert digest(q)==h and rd(v/'env.json')['pool'][b]==digest(r)
            assert rd(q)['utc']<=rd(r)['utc']
            assert len(dp10.load(d/b)['pairs'])==12
            locks[str(q.relative_to(P))]=h;locks[str(r.relative_to(P))]=digest(r)
        assert all((v/f'i{i:04d}.json').is_file()for i in range(48))
    for b in ['125','150']:
        assert all((S/f'QEight{b}'/f'i{i:04d}.json').is_file()for i in range(48))
    assert all((S/'QOld'/f'i{i:04d}.json').is_file()for i in range(8))
    return locks
def metric_run(target,task='all'):
    d=Path(target);d.mkdir(parents=True,exist_ok=False)
    locks=validate()
    write(d/'reconciled.json',dict(utc=time.time(),actual_locks=locks))
    g=answers()
    if task in ('A','all'):
        print('A0 A1 old',flush=True)
        mainA(g,d)
        print('A2 single',flush=True)
        aa10_repair_stats.collect(g,MAN,out=d/'native')
    if task in ('B','all'):
        print('B transfer and predictions',flush=True)
        statb10.extract(g,d,folders())
    if task in ('Q','all'):
        print('Q controls',flush=True)
        qq10_stats.run(S/'QEight125',S/'QEight150',S/'QOld',g,out=d/'qwen')
    print('complete',target,flush=True)
if __name__=='__main__':metric_run(*sys.argv[1:])