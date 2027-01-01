from matching import *
def analyze(cells,first):
    assert len(cells)==3
    y=np.concatenate([b['y']for b in cells])
    def get(label,field):
        return np.concatenate([b['runs'][label][field]for b in cells])
    arms={}
    base=get('base','score')
    full=(base.argmax(-1)==y)&get('base','valid')
    block_base=None
    for label in ('base','center','amplify','mean_only','roll1','roll2','roll3'):
        z=get(label,'score')
        valid=get(label,'valid')
        correct=(z.argmax(-1)==y)
        hit=correct&valid
        s=summarize(z,y)
        r=dict(choice=int(correct.sum()),full=int(hit.sum()),valid=int(valid.sum()),
               gained=int((hit&~full).sum()),lost=int((full&~hit).sum()),
               gamma_positive=s['gt'],gamma_median=s['median_gamma'],m_all=s['raw_all'],sep=s['separated'])
        if label in ('base','center'):
            free=[u for b in cells for u in b['runs'][label]['free']]
            r['stopped']=sum(int(t)for s,t in free)
            ok=np.array([bool(t and s==str(i+first))for (s,t),i in zip(free,y.ravel())]).reshape(-1,4)
            r['exact_stopped']=int(ok.sum())
            if label=='base':block_base=ok
            g=ok.sum(1)-block_base.sum(1)
            r['prefix_wins_ties_losses']=[int((g>0).sum()),int((g==0).sum()),int((g<0).sum())]
            r['exact_gain_loss']=[int((ok&~block_base).sum()),int((block_base&~ok).sum())]
            r['joint_pass_before_after']={}
            gt=details(align(z,y))[1]>0
            gt0=details(align(base,y))[1]>0
            r['joint_pass_before_after']=dict(held=int((gt & gt0).sum()),lost=int((~gt & gt0).sum()),gained=int((gt&~gt0).sum()))
        arms[label]=r
    return dict(gap=max(c['gap']for c in cells),arms=arms)
def compute(root):
    names=['natural']+['replica_'+k for k in ('sorted','opposite','together','independent')]
    out={}
    for name in names:
        cells=json.loads((root/(name+'.json')).read_bytes())
        out[name]=analyze(cells,5 if name=='natural' else 6)
        if name!='natural':
            labels=[b['y'] for b in cells]
            if name=='replica_sorted':ref=labels
            assert labels==ref
    return out
if __name__=='__main__':
    with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n')as f:print(json.dumps(compute(Path(sys.argv[1])),indent=2),file=f)
