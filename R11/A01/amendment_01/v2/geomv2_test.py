"""Deterministic in-memory fixtures. No reads from real study data or score files."""
import sys
sys.dont_write_bytecode=True
from geomv2 import *
from r11_reference import fit_shift
from types import SimpleNamespace
from collections import defaultdict
from itertools import product

def fit_fixture():
    """A synthetic repeated reader and two KV groups; position counts vary by page."""
    gen=np.random.default_rng(6122911)
    pairs=[(r,h)for r in (4,9)for h in (0,1)]
    grid=[]
    for j in range(12):
        arr={}
        for r,h in pairs:
            x=gen.standard_normal(3*(1+j%4))
            y=x+(.7 if r==4 else -1.8)+.6*h+.1*gen.standard_normal(len(x))
            if (r,h)==(4,1):y=x+12
            arr[r,h]=(x,y)
        grid.append(arr)
    def one(drop):
        rows=[];layers=defaultdict(list)
        for p in pairs:
            a,b,w=[],[],[]
            for j,row in enumerate(grid):
                if j==drop:continue
                x,y=row[p];a.extend(x);b.extend(y);w.extend([1./len(x)]*len(x))
            out=fit_shift(a,b,w)
            layer,kv=p
            c=float(np.float32(out['c']))
            layers[str(layer)].append(c)
            rows.append(dict(layer=layer,kv=kv,n=len(a),weight=sum(w),stored=c,applied=float(rounded(c)),**out))
        return dict(rows=rows,C=layers,drop=drop)
    lock=dict(all=one(-1),loo=[one(i)for i in range(12)])
    got=fit_nested('synthetic',grid,lock,None,False)
    assert got['layer_kv']['cal_fit_boundary']==.25
    assert got['constant']['cal_fit_kl']>=got['layer']['cal_fit_kl']>=got['layer_kv']['cal_fit_kl']
    assert got['layer_kv']['max_original_c_diff']<1.e-12
    lock['loo'][3]['rows'][1]['stored']+=1
    try:fit_nested('synthetic',grid,lock,None,False)
    except AssertionError:pass
    else:raise AssertionError('missed bad fold')
    return got['layer_kv']['cal_loo_kl']

def polar_fixture():
    gen=np.random.default_rng(6122911)
    m,t,b=gen.normal(size=(3,513,128))
    b[0]=t[0]
    a0=gen.random(513);a=gen.random(513)
    norm2=lambda x:np.square(x).sum(-1)
    x=erra(a0,a,norm2(m-t),norm2(b-t),norm2(m-b))
    y=norm2(a0[:,None]*(m-t)-a[:,None]*(b-t))
    np.testing.assert_allclose(x,y,rtol=0,atol=1.e-11)
    return float(np.max(abs(x-y)))

def head_fixture():
    e=np.array([[[-.3,.3,.4,.4],[-.8,-.8,.1,.1]],[[.2,.2,.6,.6],[-.2,-.2,.6,.6]]])
    k=decompose(e,[4,9],4,2,[1,1])
    t=np.concatenate([e[:1],e[1:],e[1:],e[1:]])
    k2=decompose(t,[4,9],4,2,[1,3])
    for name in k:np.testing.assert_allclose(k[name],k2[name],atol=1.e-13,rtol=0)
    wrong=decompose(t,[4,9],4,4,[1,3])
    assert k2['within_layer_kv']>wrong['within_layer_kv']
    assert decompose(t*0,[4,9],4,2,[1,3])['within_layer_kv_share']is None
    return float(k2['identity_error'])

def aggregate_fixture():
    """Synthetic paired episodes only. Check grouping, source duplication and zero exposure."""
    class Memory:
        def __init__(self):self.rows=defaultdict(list)
        def put(self,name,row):self.rows[name].append(row)
    out=Memory()
    plan=dict(groups=[[4]],readers=[[4,9]],cert={n:dict(sha='b'*64,net=1.5)for n in ('12','21')})
    src=[];links={}
    for n,r in product(('12','21'),('0','AVG1','C','-C','IP','CONST12')):
        links[n,r]=[]
        for l in [4,9]:
            tup=(l,4,int(n[0]),int(n[1]),r if r in ('IP','CONST12')else 'LS',r if n=='12'and r in ('AVG1','C','-C')else '0')
            if tup not in src:src.append(tup)
            links[n,r].append(src.index(tup))
    ids={'dev':[dict(parent='fake'+str(i),group='DEV2'if i<24 else'DEV1')for i in range(48)]}
    packets={i:{n:{r:('d'*64 if r=='IP'else'c'*64,512)for layout,r in links if layout==n}
                for n in ('12','21')}for i in range(48)}
    meta=[dict(j=j,turn=t,T=1,heads=4,kv_heads=2,src=j,history='a'*64,meta='b'*64,npz='c'*64)for j,t in product(range(48),range(2))]
    mat=np.zeros((96,len(src),4,len(METRICS)))
    for i,(r,s,k,v,g,h)in enumerate(src):
        mat[:,i,:,POS['K1_active']]=k==1
        mat[:,i,:,POS['E_read']]=9.5 if h=='C'else 10.
        mat[:,i,:,POS['E_star']]=8.
        mat[:,i,:,POS['bias_pp']]=np.arange(96)[:,None]/10
        mat[:,i,:,POS['mae_pp']]=np.arange(96)[:,None]/10
    check={}
    summarize(plan,'B_rot',dict(plan='a',table='b'),src,links,meta,packets,{'DEV':mat},ids,check,None,out)
    assert len(out.rows['geometry_only.csv'])==36 and len(out.rows['bias_components.csv'])==18
    for row in out.rows['geometry_only.csv']:
        assert row['K1_owners']==int(row['layout']=='12')and row['K1_readers']==2*row['K1_owners']
        assert row['E_C_minus_E0']==(-.5 if row['layout']=='12'else 0)
        assert row['equal_archive_pages']==(0 if row['rule']=='IP'else row['pages'])
        assert abs(row['bias_pp']-{'DEV':4.75,'DEV1':7.15,'DEV2':2.35}[row['subset']])<1.e-12
    return len(out.rows['geometry_only.csv'])

def run():
    np.testing.assert_array_equal(rounded([1+2**-8,1+3*2**-8,-(1+2**-8),-1.,0.,8.]),[1.,1+2**-6,-1.,-1.,0.,8.])
    result=dict(utc=stamp(),synthetic_only=True,inputs={f:G.digest(HERE/f)for f in (
        'geomv2.py','geomv2_fit.py','geomv2_test.py','choice_check.py')},
        E_maxerr=polar_fixture(),MSE_maxerr=head_fixture(),nested_held_kl=fit_fixture(),
        synthetic_geometries=aggregate_fixture(),ok=True)
    if len(sys.argv)>1:
        assert len(sys.argv)==2 and re.fullmatch(r'geomv2_[a-zA-Z0-9_]+\.json',sys.argv[1])
        with (HERE/sys.argv[1]).open('x',encoding='utf8')as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result)
if __name__=='__main__':run()

