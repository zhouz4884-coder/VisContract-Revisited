from pathlib import Path
import numpy as np,sys,json,itertools,collections,hashlib
from worlds import perm,comp,pairs
assert __debug__
def load(n):
    return json.loads(Path(sys.argv[n]).read_text(encoding='utf8'))
primary,check,layout=map(load,(1,2,3))
for filename,h in [('checks.py',check['hash']),('layout.py',layout['digest'])]:
    assert hashlib.sha256((Path(__file__).parent/filename).read_bytes()).hexdigest()==h
assert all(check['masked'][k][j]['values']==r['values'] for k in ('P','F') for j,r in enumerate(primary['arms'][k]))
def orbit(p):
    ix=[]
    for j in range(4):
        h=tuple((l+j)%4 for l in range(4))
        g=tuple((l-j)%4 for l in range(4))
        ix.append([perm.index(comp(h,p)),perm.index(comp(p,g))])
    return ix
r,c=np.array([orbit(p)for p in perm]).transpose(2,1,0)
def orbit_audit(Z,y,e):
    def lsm(z):
        return z-np.logaddexp.reduce(z,axis=-1,keepdims=True)
    def proof(allz):
        # Every orbit member has the same answer for this query, no label is used by the pooling rule.
        q=lsm(allz.mean(0))
        u=lsm(allz)
        labels=np.eye(4)[y]
        base_loss=-(u*labels).sum(-1).mean(0)
        pooled_loss=-(q*labels).sum(-1)
        dispersion=(np.exp(q)*(q-u)).sum(-1).mean(0)
        gap=float(abs(base_loss-pooled_loss-dispersion).max())
        assert gap<1.e-12 and float(dispersion.min())>-1.e-12
        margin=(allz*(labels-.25)).sum(-1)*4/3
        counts=(allz.argmax(-1)==y).sum(0)
        return dict(raw_nll=float(base_loss.mean()),pooled_nll=float(pooled_loss.mean()),
            reverse_kl=float(dispersion.mean()),max_identity_error=gap,pooled_hits=int((q.argmax(-1)==y).sum()),
            within_margin_var=float(margin.var(0).mean()),winning_counts=[int((counts==i).sum())for i in range(allz.shape[0]+1)])
    # Balanced query-preserving rotations vs fixed queried position.
    cyclic=np.stack([Z[ri][:,cj] for ri,cj in zip(r,c)])
    keep=np.empty_like(cyclic)
    for pi,p in enumerate(perm):
        keep[0,pi]=Z[pi]
        for step,(x,y0) in enumerate(itertools.combinations(sorted(set(range(4))-{p[e]}),2),1):
            t=list(range(4));t[x],t[y0]=t[y0],t[x]
            keep[step,pi]=Z[perm.index(comp(t,p)),[perm.index(comp(v,t))for v in perm]]
    return dict(cyclic=proof(cyclic),hold=proof(keep))

def evaluate(records,e):
    Z=np.array([t['values']for t in records],dtype=np.float64).reshape(24,24,4)
    y=np.array([[v[p[e]]for v in perm]for p in perm])
    ir=Z.mean(0,keepdims=True)
    ic=Z.mean(1,keepdims=True)
    g=Z.mean((0,1),keepdims=True)
    i=Z-ir-ic+g
    alternative=Z-(Z.sum(0,keepdims=True)-Z)/23-(Z.sum(1,keepdims=True)-Z)/23+(Z.sum((0,1),keepdims=True)-Z.sum(0,keepdims=True)-Z.sum(1,keepdims=True)+Z)/529
    assert np.max(abs(alternative-i*(24/23)**2))<1.e-9
    orbit_r=Z[r].mean(0)
    orbit_c=Z[:,c].mean(1)
    g4=orbit_r[:,c].mean(1)
    same=np.mean([Z[ri][:,ci]for ri,ci in zip(r,c)],axis=0)
    assert all(np.array_equal(y[ri][:,ci],y)for ri,ci in zip(r,c))
    mix4=Z-orbit_r-orbit_c+g4
    methods={'raw':Z,'bias':Z-g,'no_V_main':Z-ir,'no_P_main':Z-ic,'additive':ir+ic-g,'interaction':i,'cyclic16':mix4,'same_fact4':same,'Pcycle4':Z-orbit_r,'Vcycle4':Z-orbit_c}
    def rate(s):
        hit=(s.argmax(-1)==y)
        before=(Z.argmax(-1)==y)
        diff=(s*(np.eye(4)[y]-0.25)).sum(-1)*4/3
        return [int(hit.sum()),int((hit&~before).sum()),int((~hit&before).sum()),float(diff.mean()),float(diff.std()),int((np.sort(s,axis=2)[:,:,2]==s.max(2)).sum())]
    values={k: rate(m)for k,m in methods.items()}
    for k in set(methods)-{'additive'}:assert abs(values[k][3]-values['raw'][3])<1e-9
    # Same-fact, same query box. Rotate none, then swap each pair of the three irrelevant boxes once.
    pred=np.empty_like(Z)
    for pi,p in enumerate(perm):
        qs=[(pi,np.arange(24))]
        for x,y0 in itertools.combinations(sorted(set(range(4))-{p[e]}),2):
            t=list(range(4));t[x],t[y0]=t[y0],t[x]
            index=perm.index(comp(t,p))
            js=[perm.index(comp(v,t))for v in perm]
            assert np.array_equal(y[index,js],y[pi])
            qs.append((index,js))
        pred[pi]=np.mean([Z[u,w]for u,w in qs],axis=0)
    values['hold_target4']=rate(pred)
    wins=np.stack([Z[ri][:,ci].argmax(2)for ri,ci in zip(r,c)])
    votes=np.eye(4)[wins].sum(0)
    values['majority4']=rate(votes)
    for k in ('same_fact4','hold_target4'):
        assert abs(values[k][3]-values['raw'][3])<1e-9
    # Descriptive follow-up. In this template the box number and the physical row covary.
    pos=(np.array(perm)[:,e])
    fv=np.array([rec['valid']for rec in records]).reshape(24,24)
    by_pos=[]
    correct=Z.argmax(-1)==y
    for k in range(4):
        picked=(pos==k)
        by_pos.append(dict(row=k+1,choice=int(correct[picked].sum()),full=int((correct&fv)[picked].sum()),n=int(correct[picked].size)))
    # Reindex, don't infer a new outcome. All cycled cases already occurred in the factorial grid.
    reindexed=np.zeros_like(correct)
    for j in range(4):
        a=(pos+j)%4==0
        reindexed[a]=correct[r[j][a]][:,c[j]]
    assert int(reindexed.sum())==4*by_pos[0]['choice']
    return dict(position=by_pos,first_reindexed_hits=int(reindexed.sum()),orbit_audit=orbit_audit(Z,y,e),whole_vocab_correct=sum(int(t['valid']and t['idx']==target) for t,target in zip(records,y.ravel())),valid=sum(t['valid']for t in records),methods=values)

diagnosis={}
for label in ['masked','ordinary']:
    diagnosis[label]={k:evaluate(check[label][k],idx) for idx,k in enumerate(('F','F_B','F_C','F_D'))}
vrows=primary['arms']['V']
frows=primary['arms']['F']
def position(label,restricted):
    counts=collections.Counter()
    kinds=collections.Counter()
    def hit(rec,g):return rec['idx']==g and (restricted or rec['valid'])
    for (pi,vi),p0,v0,f0 in zip(pairs,check['masked'][label],vrows,frows):
        row=perm[pi][0];correct=perm[vi][row]
        key=''.join('1' if q else '0' for q in (hit(p0,row),hit(v0,correct),hit(f0,correct)))
        counts[key]+=1
        kind=('box'if p0['valid'] else 'code'if p0['token']in '5678'and len(p0['token'])==1 else 'other')
        kinds[kind]+=1
    return dict(events=dict(counts),position_format=dict(kinds),right_P=sum(n for k,n in counts.items() if k[0]=='1'),
        components_both=sum(n for k,n in counts.items() if k[:2]=='11'),components_both_F_wrong=counts['110'])
position_test={k:{'all':position(k,False),'choice':position(k,True)} for k in ('P','P_wording','P_prefix')}
# index h holds all rows at their original positions with the box numerals advanced by h.
# choose row shift i and label shift j by transforming to new physical rows, then adding offset j-i.
z=np.array([[t['values']for t in layout['arms'][str(h)]]for h in range(4)]).reshape(4,24,24,4)
truth=np.array([[v[p[0]]for v in perm]for p in perm])
def score(mat):
    d=np.sort(mat,-1)
    return dict(correct=int((mat.argmax(-1)==truth).sum()),ties=int((d[:,:,2]==d[:,:,3]).sum()),
        minimum_top_gap=float((d[:,:,3]-d[:,:,2]).min()))
def rotate(i,j):
    return z[(j-i)%4][r[i]][:,c[i]]
def av(indices):
    return np.mean([rotate(i,j) for i,j in indices],axis=0)
out={}
for key,ix in [('row_only',[(i,0)for i in range(4)]),('rename_only',[(0,j)for j in range(4)]),
               ('both',[(i,i)for i in range(4)]),('all',list(itertools.product(range(4),repeat=2)))]:
    out[key]=dict(conditions=[score(rotate(i,j)) for i,j in ix],average=score(av(ix)))
assert out['both']['average']['correct']==diagnosis['masked']['F']['methods']['same_fact4'][0]
results=dict(method_columns=['correct','fixed','broken','mean_margin','sd_margin','ties'],denominator=576,
  diagnosis=diagnosis,position=position_test,layout=out,identical_primary_replay=True,
  ordinary_control_gap=check['ordinary_control_gap'],layout_recheck_gap=layout['recheck_max'],
  hashes={'checks.py':check['hash'],'layout.py':layout['digest']})
with Path(sys.argv[4]).open('x',encoding='utf8',newline='\n')as f:
    print(json.dumps(results,indent=2,allow_nan=False),file=f)
