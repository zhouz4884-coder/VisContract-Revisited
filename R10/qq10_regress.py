"""Explicit old 8-page replay. Imports no legacy driver and scans no folders."""
from pathlib import Path
import hashlib,json,torch
import qq10 as q

OLD=(68,80,36,62,61,14,81,50)
BYTES=('65947d066cfa91fcee6150bc363aa110d693ea667d7ce17c9df6aa8d9bf60d17',
       'b63790b2c27c94872d1347a31ebf0f6aedb6da6f4eb7e0826bce2879e6402f6c',
       'f52baeb48ba922ce9e2ef10c74eb466afbfea1acf7a227a91bfcb966f3b5b264',
       '77efdce3572fa5bf368fdf13ad8a275315f7230cf8292ecd0f66da7befa3bac2',
       'b5eb90963739c3bef70141ebaf8b423b47385212a92f956d1d6d4fde1ddaeb54',
       'aab19a712b9269a522726419b7f990c1581eb5ac11e19231b859d42c174e3b35',
       'ad462949f387e73175137691e1f0886c4bfab77f1fcd922efc9da89e3cdea72c',
       '334186ba37d017cd0a72c934dfc033b3ba64e4eb000f4b5f5f8b3e1edd8fb31c')
ENV='895f55a3cf0a74aabd6ead84b9b2725d8bb250dad8e2ccdb43d3a3bb14b854b9'
def pinned(folder,index):
    """folder must be an explicitly authorized copy of R9 Qfixed. No parent directory enumeration."""
    if index not in OLD:raise ValueError('not a Qfixed index')
    root=q.regular(folder)
    if root.name!='Qfixed' or not root.is_dir():raise ValueError('expected Qfixed directory')
    i=OLD.index(index)
    path=q.regular(root/f'i{i:04d}.json')
    assert path.is_file() and q.digest(path)==BYTES[i]
    data=json.loads(path.read_bytes());assert data['index']==index
    return data
def id_receipt(folder):
    path=q.regular(Path(folder)/'env.json')
    assert path.parent.name=='Qfixed' and q.digest(path)==ENV
    old=json.loads(path.read_bytes())
    assert old['indices']==list(OLD) and old['files']==q.PINS and old['source']==q.SOURCE
    assert old['heads']==[q.QH,q.H,q.D] and old['stop']==[151645,151643] and not old['window']
    assert old['weights']=={f'model-{i:05d}-of-00005.safetensors':s for i,s in enumerate(q.SIZES,1)}
    assert old['stage']=='qwen'
    return [(i,pinned(folder,i)['src'])for i in OLD]
def concat_hash(side_bytes):
    """side_bytes(layer,side,bit) returns the old-format payload only, no metadata."""
    state=hashlib.sha256()
    for i in range(28):
        for side in (0,1):
            for bit in (2,3):state.update(side_bytes(i,side,bit))
    return state.hexdigest()
def compare_answers(a,b):
    agree=0
    for i,j in zip(a['ids'],b['ids']):
        if i!=j:break
        agree+=1
    return dict(sequence=a['ids']==b['ids'] and a['eos']==b['eos'],text=a['text']==b['text'],
                common_tokens=agree,new_length=len(a['ids']),old_length=len(b['ids']))
@torch.no_grad()
def replay(p,image,qs,index,folder,tables=None,code_sha=None,batch45=True):
    """Use only after membership confirmation. tables may add u33,u22 from the common LS archive."""
    old=pinned(folder,index);m=p.model
    assert old['src']==p.src and old['qids']==[x['id']for x in qs]
    assert (p.n,p.s,p.end,p.start+p.delta)==(old['n'],old['s'],old['cut'],old['start'])
    assert p.grid.tolist()==old['grid']
    assert q.hash_tensor(p.ids)==old['image_prefix_sha']and q.hash_tensor(p.pos)==old['position_sha']
    if code_sha is not None:assert code_sha==old['codes']['codes_sha']
    tables={} if tables is None else tables
    assert set(tables)<={'u33','u22'}
    entries={'full':p.blocks,**tables}
    order=['full','u33','u22']
    observations=[]
    for t,key in enumerate(('first','second')):
        ans=old['first']['answers']['full']['text'] if t else None
        f,x=q.bind(p,image,qs[0]['q'],ans,qs[1]['q']if t else None)
        assert q.hash_tensor(f['input_ids'][:,p.start:])==old[key]['history_sha']
        raw=m.net(**f,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
        native=q.native(m,f)
        rec=dict(turn=t+1,history=old[key]['history_sha'],suffix_len=len(x),
                 native_vs_old=compare_answers(native,old[key]['native']),branches={})
        matched=None
        if batch45:
            # Preserve batch shape 45 and slot numbers of the natural branches only.
            # Other slots are inert full rows. We do not rerun the 42 non-target interventions.
            padded=[entries.get(name,p.blocks)for name in order]+[p.blocks]*42
            z,ys=q.Replay(p,padded).answer_rows([x]*45)
            assert torch.equal(z[0],z[-1]) and ys[0]==ys[-1]
            matched=z,ys
        for name,table in entries.items():
            corpus=old[key]['answers'][name]
            z1,ys1=q.Replay(p,[table]).answer_rows([x])
            l=z1[0]
            one=compare_answers(ys1[0],corpus)
            one.update(top_matches=int(l.argmax())==old[key]['diagnostic']['top'][name],
                       logits_sha=q.hash_tensor(l),result=ys1[0])
            if name=='full':
                delta=raw.double().log_softmax(-1);lp=l.double().log_softmax(-1)
                one.update(kl_native=float((delta.exp()*(delta-lp)).sum()),max_abs=float((raw-l).abs().max()),
                           native_match=compare_answers(ys1[0],native))
            if matched is not None:
                j=order.index(name);row=matched[0][j]
                lp=matched[0][0].double().log_softmax(-1)
                kl=float((lp.exp()*(lp-row.double().log_softmax(-1))).sum())
                one.update(b45=compare_answers(matched[1][j],corpus),batch_solo=compare_answers(matched[1][j],ys1[0]),
                   b45_same_top=int(row.argmax())==old[key]['diagnostic']['top'][name],
                   b45_kl_delta=kl-old[key]['diagnostic']['loss'][name],b45_max_solo=float((row-l).abs().max()))
            rec['branches'][name]=one
        observations.append(rec)
    return dict(index=index,src=p.src,cut=p.start,delta=p.delta,shape45=batch45,
                codes_checked=code_sha is not None,old_sha=BYTES[OLD.index(index)],checks=observations)

