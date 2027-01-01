from matching import *
def analyze(p):
    cells=json.loads(p.read_bytes())
    assert len(cells)==4 and all(b['layer']==16 for b in cells)
    tag=cells[0]['layer']
    if p.name=='patch.json':assert int(np.argmax(cells[0]['metrics']))==tag
    source=cells[1:] # block 0 is reserved for layer selection
    def arr(key):return np.concatenate([b[key]for b in source])
    y=arr('y')
    results={}
    def field(name,k):return np.concatenate([b['runs'][name][k]for b in source])
    def arms(name):
        z=field(name,'score')
        pred=z.argmax(-1)
        valid=field(name,'valid')
        return z,pred==y,(pred==y)&valid,valid
    for name in source[0]['runs']:
        z,correct,full,valid=arms(name)
        baseline=name.split('_')[0] if '_' in name else 'direct'
        ref,hit,fh,_=arms(baseline)
        col=summarize(z,y)
        m=z[np.arange(len(z))[:,None],idx,y]-np.where(np.eye(4)[y].astype(bool),-np.inf,z).max(-1)
        audit=[s['runs'][name]['meta'] for s in source]
        metrics={k:max(b[k]for b in audit) for k in audit[0]}
        results[name]=dict(matching=col,full=int(full.sum()),valid=int(valid.sum()),
            mean_true_vs_best_wrong=float(m.mean()),paired_reference=baseline,
            fixed_choice=int((correct&~hit).sum()),broken_choice=int((~correct&hit).sum()),
            fixed_native=int((full&~fh).sum()),broken_native=int((~full&fh).sum()),audit_max=metrics)
    def tensor(t):return np.concatenate([b['logits'][t] for b in source],0).transpose(0,2,1,3)
    loc=arr('targetrow')
    L0,L2=tensor(0),tensor(1)
    H=np.eye(4)-.25
    d=(L0-L2)@H
    mh=np.array([align(u,np.repeat(loc[:,None,:],14,axis=1)) for u in (L0,L2)])
    gm=[details(l)[1]for l in mh]
    common=d.mean(-2,keepdims=True)
    resid=d-common
    total=(d*d).sum()
    assert np.allclose((H@d),resid) and abs(total-((resid**2).sum()+4*(common**2).sum()))<1e-6
    checks=dict(n_heads=int(gm[0].size),direct_positive=int((gm[0]>0).sum()),
                two_positive=int((gm[1]>0).sum()),relative_energy_share=float((resid**2).sum()/total),
                median_head_gamma=[float(np.median(x))for x in gm],mean_mass=np.mean([b['mass']for b in source],axis=(0,2,3,4)).tolist())
    return dict(layer=tag,development_max_mass_layer=int(np.argmax(cells[0]['metrics'])),test_prefixes=len(y),heads=checks,arms=results)
if __name__=='__main__':
    r={name:analyze(Path(sys.argv[1])/(name+'.json')) for name in ('patch','patch_fmt')}
    with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n')as f:print(json.dumps(r,indent=2),file=f)
