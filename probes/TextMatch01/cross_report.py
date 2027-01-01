from matching import *
def go(root,t):
    sym=json.loads((root/(t+'_sites.json')).read_bytes())
    new=[b['arms'] for b in sym]
    assert len(new)==len(sym)==24
    arr=lambda name:np.array([x[name]for x in sym])
    get=lambda k,f:np.array([x[k][f]for x in new])
    if t!='extra':
        ref=json.loads((root/(t+'_causal.json')).read_bytes())
        assert np.array_equal(arr('truth'),np.array([b['truth']for b in ref]))
        for name in ('score','valid'):
            assert np.array_equal(get('base',name),np.array([b[name]for b in ref]))
    assert np.array_equal(arr('truth')[:,0],arr('truth')[:,3])
    assert np.array_equal(arr('truth')[:,1],arr('truth')[:,2])
    y=arr('truth');w=y[:,[2,3,0,1]]
    changed=y!=w
    assert changed.sum()==192
    take=lambda z,t:np.take_along_axis(z,t[...,None],axis=-1)[...,0]
    ref=get('base','score').argmax(-1)
    results={}
    for k in new[0]:
        z=get(k,'score')
        pred=z.argmax(-1)
        valid=get(k,'valid')
        counts=lambda a:dict(target=int((a&changed).sum()),control=int((a&~changed).sum()))
        align_score=(take(z,y)-take(z,w))
        byblock=align_score[changed].reshape(24,8).mean(-1)
        results[k]=dict(visible=counts(pred==y),donor=counts(pred==w),
            visible_native=counts(valid&(pred==y)),donor_native=counts(valid&(pred==w)),
            changed=counts(pred!=ref),rescued=counts((pred==y)&(ref!=y)),lost=counts((pred!=y)&(ref==y)),
            mean_visible_advantage=float(byblock.mean()),median_advantage=float(np.median(byblock)),
            changed_visible_to_donor=int((changed&(ref==y)&(pred==w)).sum()),
            matching=summarize(z.reshape(-1,4,4),y.reshape(-1,4)))
        if k=='base':bl=byblock
        target_gap=align_score[changed].reshape(24,4,2).mean(-1)
        # average of the two aligned gaps is the pair-cycle on the two swapped questions.
        results[k]['pair_positive']=int((target_gap>0).sum())
        if k=='base':base_pairs=target_gap
        results[k]['pair_flip']=int(((base_pairs>0)&(target_gap<0)).sum())
        results[k]['to_donor_positive']=int((target_gap<0).sum())
        results[k]['donor_shift_blocks']=int((byblock<bl).sum())
    return results
if __name__=='__main__':
    out={t:go(Path(sys.argv[1]),t)for t in ('1234','KMRT','extra')}
    with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n')as f:print(json.dumps(out,indent=2),file=f)
