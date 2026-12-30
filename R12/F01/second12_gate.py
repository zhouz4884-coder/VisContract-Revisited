"""Independent R12 §11 audit. Decision predicates operate on anonymized means and intervals."""
import numpy as np
from second12_family import IMPL,POPS,STRATA,XGROUPS,HALF,route,desc

def judge(tables,aux,technical,external_verified):
    """No point or interval is computed from another route's report."""
    proof=[]
    why=[]
    def test(key,x,op,y):
        actual=None if x is None else float(x)
        ok=actual is not None and {'>':actual>y,'>=':actual>=y,'<':actual<y,'<=':actual<=y,'==':actual==y}[op]
        proof.append(dict(key=key,x=actual,op=op,threshold=y,margin=None if actual is None else actual-y,passed=bool(ok)))
        return bool(ok)
    def flag(key,v):
        return test(key,bool(v),'==',1)
    def row(key):
        name,col=key.split('.',1)
        return tables[name]['rows'][col]
    def positive(key):
        on=flag(key+'.active',row(key)['active'])
        return test(key+'.lo',row(key)['lo'],'>',0.) and on
    def negative(key):
        on=flag(key+'.active',row(key)['active'])
        return test(key+'.hi',row(key)['hi'],'<',0.) and on
    def directions(key):
        return all([test(key+'.'+b,row(key)[b],'>',0.) for b in ['dev2','dev1']])
    def info(key):
        x=aux.get(key)
        return desc(x) if x is not None else None
    def plus(key,b='mean'):
        x=info(key)
        return test(key+'.'+b,x[b] if x else None,'>',0.)
    def two(key):
        return all([plus(key,b) for b in ('dev2','dev1')])
    def pair(p):
        a=row(p+'.I')['mean']
        return test(p+'.G12>=.75I',row(p+'.G12')['mean'] if a is not None else None,'>=',0. if a is None else .75*a)

    valid=all([flag('technical',technical)]+[flag(k+'.complete',tables[k]['complete']) for k in ('FA','FC1','FB','FC2')])
    a={};rob={};mechanism={};uncertain={};both_positive={};a22={};notes={}
    for population in POPS:
        f='FA.'+population
        i=f+'.I'; d=f+'.D00'; g=f+'.G12'; other=f+'.G21'; end=f+'.D11'
        tests=[positive(d),positive(i),positive(g),test(i+'.mean',row(i)['mean'],'>=',5.),
               test(g+'.mean',row(g)['mean'],'>=',5.),pair(f)]
        d00=row(d)['mean'];d11=row(end)['mean']
        tests.append(test(f+'.absD11<D00',abs(d11) if d00 is not None and d11 is not None else None,'<',d00 or 0.))
        for k in [i,g]:
            tests.extend([directions(k),test(k+'.loo_min',row(k)['loo_min'],'>',0.),test(k+'.n_nonzero',row(k)['n_nonzero'],'>=',8)])
        if population=='G':
            tests.extend([plus('drop.'+m+'.I') for m in 'BENM'])
        a[population]=all(tests)
        both_positive[population]=all(tests[1:3])
        uncertain[population]=all([test(k+'.hi',row(k)['hi'],'>=',5.) for k in [i,g]])
        oo=row(other)
        disclose21=oo['mean'] is None or oo['lo'] is None or min(oo['mean'],oo['lo']) < -2.
        if disclose21:why.append(population+' G21 potential deterioration over 2 U')
        keys=['all.I','all.G12','stress.I','soft.I','nkl.I','uncapped.G12','first_soft.G12','nkl.G12']
        r=[plus(population+'.'+s) for s in keys]
        stability_only=not any(r[5:])
        rob[population]=all(r[:3]) and any(r[3:5]) and not stability_only
        cf=['FC1.'+population+'.'+s for s in IMPL]
        ck=[positive(s+'.K_given_V') for s in cf]
        passage={}
        for ch in ('phi_a','phi_m'):
            tests=[(positive(s+'.'+ch),directions(s+'.'+ch)) for s in cf]
            passage[ch]=all(all(p) for p in tests)
        mechanism[population]=all(ck) and any(passage.values())
        mass=all([positive(s+'.phi_diff') for s in cf])
        internal=all([negative(s+'.phi_diff') for s in cf])
        a22[population]=all([plus(population+'.a22.D00'),two(population+'.a22.I'),two(population+'.a22.G12')])
        e=row(end)
        side='UNRESOLVED'
        if e['active'] and e['lo'] is not None and e['hi'] is not None:
            if e['lo']>2.:side='K'
            elif e['hi']< -2.:side='V'
            elif e['lo']>=-2. and e['hi']<=2.:side='WITHIN_2'
        notes[population]=dict(orientation=side,strict_reverse=positive(d) and negative(end),
            G21_disclose=disclose21,generation_boundary=stability_only,
            proxy_sign={k:info(population+'.'+k)['mean'] if info(population+'.'+k) is not None else None for k in keys[3:]},
            channel=passage,mass_dominant=mass,content_dominant=internal)
    b={}
    for s in STRATA:
        m='FB.'+s+'.'
        recovery=all([positive(m+'RF_ISO'),positive(m+'RT_RAW')])
        dependence=all([positive(m+k) for k in ('RF_RAW','ref','clean','cal')])
        h=positive(m+'AH')
        hc=row(m+'AHc')
        rt=row(m+'RT_RAW')
        mostly=all([dependence,bool(rt['active']),test(m+'RT_RAW.hi',rt['hi'],'<=',0.)])
        gap=all([h,bool(hc['active']),test(m+'AHc.hi',hc['hi'],'<=',0.)])
        b[s]=dict(recovery=recovery,background=dependence,major_compensation=mostly,high_changed=gap)
    bg=any(v['recovery'] or v['background'] for v in b.values())
    x={}
    for s in XGROUPS:
        p='FX.'+s
        capable=external_verified if s.endswith('_ext') else True
        x[s]=all([positive(p+'.I'),positive(p+'.G12'),directions(p+'.I'),directions(p+'.G12'),
                  plus(p+'.D00'),pair(p),flag(p+'.verified',capable)])
    xr=any(x[s] for s in XGROUPS if s.endswith('_rtn'))
    xe=any(x[s] for s in XGROUPS if s.endswith('_ext'))
    verdict,potential=route(valid,tuple(a.values()),tuple(rob.values()),tuple(mechanism.values()),bg,xr or xe,
                            tuple(both_positive.values()),tuple(uncertain.values()),any(a22.values()))
    return dict(verdict=verdict,publication_potential=potential,technical_valid=valid,A=a,R=rob,M=mechanism,B=bg,
                X_rtn=xr,X_external=xe,audit=dict(thresholds=proof,notes=notes,disclose=why,B=b,X=x,
                                                unresolved=uncertain,positive=both_positive,A22=a22))
