"""Pre-feedback regression for exact model CAL records, not answer scores."""
from guard12 import *
from freeze12 import validate
def review():
    report=[]
    for c in ('Q_rot','Q_rtn','Q_kivi'):
        a=D/'cal/CalQ'/c;b=D/'cal/CalQ2'/c
        assert len(validate(c,'CalQ2')['logs'])==12*(2 if c.endswith('kivi')else 5)
        for j in range(12):
            u=rd(a/f'i{j:02d}.json');v=rd(b/f'i{j:02d}.json')
            assert u['archive']==v['archive']and u['cal_check']==v['cal_check']
            for name,grid in u['grids'].items():
                m=v['grids'][name]
                assert name in v['grids']and grid['default_logits']==m['default_logits']
                err=max(abs(x-y)for p,q in zip(grid['raw'],m['raw'])for x,y in zip(p,q))
                assert err<=1.e-8,err
                report.append(dict(cell=c,j=j,grid=name,err=err,sha=key(m['raw']),same_scope=name.startswith('ALL')and 'GLOBAL_'+name.split('_')[1] in u['grids']))
            if c.endswith('kivi'):assert set(u['grids'])=={'ALL_24','ALL_42'}
    print('OK',len(report),max(x['err']for x in report),save(D/'audit/CalQ2_check.json',dict(at=utc(),rows=report,source=hfile(D/'audit/rev03.json'))))
if __name__=='__main__':review()
