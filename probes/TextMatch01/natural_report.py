from matching import *
from itertools import permutations
def compute(root):
    cells=json.loads((root/'natural.json').read_bytes())
    assert len(cells)==3
    y=np.concatenate([b['y']for b in cells])
    assert np.array_equal(y,np.concatenate([b['y']for b in json.loads((root/'patch.json').read_bytes())[1:]]))
    def get(label,field):
        return np.concatenate([b['runs'][label][field]for b in cells])
    arms={}
    base=get('base','score')
    choice=(base.argmax(-1)==y)
    full=choice & get('base','valid')
    p=Path(sys.argv[2])
    check=json.loads(p.read_bytes())
    records=check['ordinary']
    old=np.stack([[t['values']for t in records[s]]for s in ('F','F_B','F_C','F_D')],1)
    # Independently duplicate the deterministic subset without importing model code.
    import random
    R=random.Random(16433)
    cs=list(zip(R.sample(perm,24),R.sample(perm,24)))+list(zip(R.sample(perm,24),R.sample(perm,24)))
    cs=list(dict.fromkeys(cs))[8:32]
    pred_rows=[perm.index(x)*24+perm.index(v) for x,v in cs]
    assert np.array_equal(y,[[v[i] for i in p]for p,v in cs])
    assert np.array_equal(old[pred_rows].argmax(-1),base.argmax(-1))
    assert np.array_equal(get('base','token').reshape(24,4),[[records[s][j]['token_id']for s in ('F','F_B','F_C','F_D')] for j in pred_rows])
    H=np.eye(4)-.25
    for label in cells[0]['runs']:
        z=get(label,'score')
        valid=get(label,'valid')
        correct=(z.argmax(-1)==y)
        hit=correct&valid
        s=summarize(z,y)
        d=(z-base)@H
        power=(d*d).sum()
        r=dict(choice=int(correct.sum()),full=int(hit.sum()),valid=int(valid.sum()),
          gained=int((hit&~full).sum()),lost=int((full&~hit).sum()),choice_gained=int((correct&~choice).sum()),choice_lost=int((~correct&choice).sum()),
          gamma_positive=s['gt'],gamma_median=s['median_gamma'],m_all=s['raw_all'],sep=s['separated'],
          centered_change_fraction=float(((H@d)**2).sum()/power) if power>0 else None)
        if label in ('base','center'):
            free=[u for b in cells for u in b['runs'][label]['free']]
            r['stopped']=sum(int(t)for s,t in free)
            r['exact_stopped']=sum(int(t and s==str(i+5))for (s,t),i in zip(free,y.ravel()))
        arms[label]=r
    return dict(main_layer=16,raw_replay_gap=float(np.max(abs(old[pred_rows]-base))),native_gap=max(b['gap']for b in cells),
        max_mass_drift=max(r['audit']['mass_change']for b in cells for r in b['runs'].values()),
        max_double_centered_score_drift_at_edit=max(r['audit'].get('interaction_change',0)for b in cells for r in b['runs'].values()),
        arms=arms)
if __name__=='__main__':
    out=compute(Path(sys.argv[1]))
    with Path(sys.argv[3]).open('x',encoding='utf8',newline='\n')as f:print(json.dumps(out,indent=2),file=f)
