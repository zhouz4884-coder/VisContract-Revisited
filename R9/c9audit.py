"""Read-only audit for c9fit output; no task results or reference answers.

python -B c9audit.py RUN/c54
Redirect stdout to a NEW path if a persistent copy is wanted.
"""
import sys
import json
import hashlib
import itertools
import numpy as np
from pathlib import Path
import c9dp


def _eq(x,y):
    assert np.allclose(x,y,rtol=1.e-9,atol=5.e-12),np.max(np.abs(np.array(x)-np.array(y)))


def validate_page(meta,p):
    S=meta['S']
    center=np.asarray(p['raw'][S]['projections'],float)
    a=np.asarray(p['anchor_a'])
    ranks=['P']+['rnd'+str(k) for k in range(8)]
    assert a.shape==(9,8)
    assert p['zero_inject_equal'] and p['T'] in range(1,5)
    assert sum(t['k'] for t in p['top_basis'])==8
    assert p['seeds']==[s+p['index'] for s in meta['seed0']]
    assert p['forward_calls']==2*sum(map(len,meta['menu']))-len(meta['anchor'])+3+(11 if p['audit'] else 0)
    assert p['reverse_calls']==(36 if p['audit'] else 8)
    for i,row in enumerate(p['raw']):
        u=meta['menu'][i].index(meta['anchor'][i])
        delta=np.asarray(row['projections'])
        _eq(delta[u],0.)
        for name,value in (('CF',np.mean(row['CF_D'],axis=-1)),('CC',np.mean(row['CC_D'],axis=-1)),
                           ('F',np.array(row['full_fisher'])),('CF_first',np.array(row['CF_D'])[:,0]),
                           ('CC_first',np.array(row['CC_D'])[:,0])):
            _eq(p['U'][name][i],value-value[u])
        _eq(p['anchor_kl'],row['CC_D'][u])
        _eq(row['lost_energy'],row['d_energy']-np.square(delta[:,0]).sum(1))
        assert np.min(row['lost_energy'])>-1.e-10
        for j,name in enumerate(ranks):
            cost=((a[j]+delta[:,j])**2).sum(-1)
            _eq(p['U'][name][i],cost-cost[u])
            if i!=S:
                _eq(p['I']['Pc' if j==0 else name][i],2*delta[:,j]@center[:,j].T)
        if i==S:continue
        inter=row['interaction']
        gt=np.array(inter['Gtok'])
        _eq(p['I']['G'][i],gt.mean(axis=-1))
        _eq(p['I']['G_first'][i],gt[:,:,0])
        each=np.array(inter['per_reader'])
        base=a[0]+delta[:,None,0]+center[None,:,0]
        for start,scope in ((0,'all'),(1,'later')):
            h=each[start:].sum(0)
            _eq(inter['h_'+scope],h)
            _eq(p['I']['R_'+scope][i],((2*base+h)*h).sum(-1))


def conditional(meta,pages,drops,weights):
    """Every equal-cost within-source row comparison at every fixed center option."""
    S=meta['S']
    index=[]
    data={}
    schemes=c9dp.assignments(pages[0]['U'])
    for i,menu in enumerate(meta['menu']):
        if i==S:continue
        for j,k in itertools.combinations(range(len(menu)),2):
            if sum(menu[j])!=sum(menu[k]):continue
            for v in range(len(meta['menu'][S])):
                index.append((i,j,k,v))
    assert index
    for name,(u,edges) in schemes.items():
        values=[]
        for p in pages:
            a=p['U'][u];b=p['I']
            values.append([a[i][k]-a[i][j]+sum(b[e][i][k][v]-b[e][i][j][v] for e in edges)
                           for i,j,k,v in index])
        data[name]=weights@np.asarray(values)
    signs={k:np.sign(v) for k,v in data.items()}
    names=[('CF','CC'),('CC','CG'),('CG','CH'),('CH','CH_all'),('FF_unary','CP_unary'),
           ('FF_pair','CP_pair'),('CG','FF_pair'),('CC','FF_unary'),('CP_pair','CP'),('CP','CP_all')]
    for n in range(8):
        names.extend([('FF_pair',f'rnd{n}_pair'),('FF_unary',f'rnd{n}_unary')])
    agreements={}
    for a,b in names:
        # Zero takes the lexicographically earlier action.
        disagree=(signs[a][0]<0)!=(signs[b][0]<0)
        agreements[a+'_vs_'+b]=dict(choices_changed=int(disagree.sum()),
                  sign_diff=int((signs[a][0]!=signs[b][0]).sum()),
                  exact_tie_first=int((signs[a][0]==0).sum()),
                  exact_tie_second=int((signs[b][0]==0).sum()),
                  abs_difference_mean=float(np.abs(data[a][0]-data[b][0]).mean()))
    stability={}
    for k,v in data.items():
        worst=np.abs(v-v[0]).max(1)
        switch=((v<0)!=(v[0]<0)).sum(1)
        result={}
        for j in (1,2):
            ix=[r for r,d in enumerate(drops) if len(d)==j]
            if not ix:continue
            h=ix[int(worst[ix].argmax())]
            result['omit'+str(j)]=dict(n=len(ix),any_changed=int((switch[ix]>0).sum()),
                    max_switches=int(switch[ix].max()),worst_abs_delta=float(worst[h]),worst_drop=drops[h])
        stability[k]=result
    return dict(denominator=len(index),scope='within one physical source, tied K+V sum, each center fixed',
                agreements=agreements,stability=stability)


def numerical(meta,pages,layouts,folds):
    for p in pages:validate_page(meta,p)
    drops,W=c9dp.folds(len(pages))
    assert drops==folds['drop_pages']
    neutral={}
    for name,layout in layouts.items():
        assert sum(w*sum(a) for w,a in zip(meta['width'],layout))==meta['cap']
        neutral[name]=dict(anchor_same=layout==meta['anchor'],
                 same_as_CG=layout==layouts['CG'],same_as_CH=layout==layouts['CH'],
                 same_as_FF_pair=layout==layouts['FF_pair'],
                 proxies=folds['methods'][name]['cost_concentration'])
    checks=[]
    for p in pages:
        loss=sum(sum(r['lost_energy']) for r in p['raw'])
        total=sum(sum(r['d_energy']) for r in p['raw'])
        row=dict(index=p['index'],T=p['T'],avg_tail=float(np.mean([b['tail'] for b in p['top_basis']])),
                 lost_sum=loss,full_sum=total,ratio=loss/total if total else None,
                 attention_error=max(p['attention_error']),time_bias=p['max_time_bias'])
        if p['audit']:
            e=p['audit']['extra']; z=p['audit']['direct']
            row['fixed_check']={'K8':z['R_later'],'grid_abs_delta':p['audit']['grid_diff'],
                                **{k:v['R_later'] for k,v in e.items() if k.startswith(('K','rand'))}}
            row['finite_later']=[{k:r[k] for k in ('step','cosine','kl_at_plus','diff','h_norm','fd_norm')}
                                  for r in e['finite_later']]
        checks.append(row)
    fp=sum(v['full_sum'] for v in checks)
    return dict(n=len(pages),cap=meta['cap'],unique_layouts=len({str(v) for v in layouts.values()}),
                lost_Fisher_fraction_unweighted_menu=sum(v['lost_sum'] for v in checks)/fp if fp else None,
                pages=checks,layouts=neutral,comparisons=conditional(meta,pages,drops,W))


def read(folder):
    base=Path(folder)
    get=lambda name:json.loads((base/name).read_bytes())
    for k,v in get('time.json')['artifacts'].items():
        assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v
    meta=get('meta.json')
    pages=[get(f'page{i:02d}.json') for i in range(meta['count'])]
    lo,folds=get('layouts.json'),get('folds.json')
    assert len({p['src'] for p in pages})==len(pages)
    assert [p['index'] for p in pages]==list(range(meta['count']))
    assert [p['parent'] for p in pages]==meta['parents']
    return numerical(meta,pages,lo,folds)


if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),ensure_ascii=False,allow_nan=False,indent=1))

