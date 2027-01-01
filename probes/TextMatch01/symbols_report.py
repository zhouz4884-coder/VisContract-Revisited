from matching import *
def read_blocks(root,tag):
    blocks=json.loads((root/(tag+'.json')).read_bytes())
    assert len(blocks)==24
    def arr(k,dtype=None):return np.array([b[k]for b in blocks],dtype=dtype)
    z,y,targets=arr('score'),arr('truth'),arr('targets')
    correct=(z.argmax(-1)==y)
    valid=arr('valid')
    truth_pos=arr('physical')[:,None]
    hitrow=(z.argmax(-1)==truth_pos)
    xs=z.reshape(-1,4,4);ys=y.reshape(-1,4)
    d=[];ab=[];neg=[];by_cell=[];sensitive=0;selective=0
    for b,t in enumerate(targets):
        for i in range(4):
            if i not in t:
                neg.append(len(set(z[b,:,i].argmax(-1)))>1)
                continue
            a,c=y[b,:2,i]
            assert a!=c
            m=z[b,:,i,a]-z[b,:,i,c]
            d.append(m@[1,-1,-1,1]/4)
            ab.append((m*[1,-1,-1,1]>0).all())
            by_cell.append(correct[b,:,i])
            sensitive+=int(len(set(z[b,:,i].argmax(-1)))>1)
        selective+=int((correct[b][:,t]).all())
    pair=arr('delta')
    # block, target, term, layer, query head. Absolute values describe responses, not causal attributions.
    abs_terms=np.abs(pair).mean((0,1,3,4))
    assert pair.shape==(24,2,4,24,14)
    return dict(matching=summarize(xs,ys),assignment=assignments(xs,ys),native_correct=int((correct&valid).sum()),
        native_valid=int(valid.sum()),raw_by_four_cell=correct.sum((0,2)).tolist(),
        conflicts=int((y!=truth_pos).sum()),symbol_when_conflict=int((correct&(y!=truth_pos)).sum()),
        row_when_conflict=int((hitrow&(y!=truth_pos)).sum()),squares=len(d),positive=int((np.array(d)>0).sum()),
        negative=int((np.array(d)<0).sum()),median_D=float(np.median(d)),both_candidates=int(sum(ab)),
        four_correct=int(np.array(by_cell).all(1).sum()),blocks_both_targets_all=selective,
        target_changed=sensitive,unaffected_changed=int(sum(neg)),mean_abs_terms=abs_terms.tolist(),
        max_attention_error=max(arr('attention_gap')),max_native_error=max(arr('native_err')),
        subnormal=int(arr('subnormal').sum()),replay_gap=blocks[0]['gap'])
if __name__=='__main__':
    root=Path(sys.argv[1])
    payload={s+'_'+t:read_blocks(root,s+'_'+t)for s in ['1234','KMRT'] for t in ['causal','split']}
    with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n')as f:print(json.dumps(payload,indent=2),file=f)
