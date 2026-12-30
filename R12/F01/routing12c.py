from store12 import *
from design12 import name,rows,generate
import intervene12 as mech
import geo12
def arms(cell,stage):
 return list(rows(cell,'P0' if stage=='cross'else stage))
def gname(layout,g):
 if g=='-':return layout
 return 'A22_'+('K'if layout=='12'else'V')+g
def policy(cal,sc='GLOBAL'):
 ext=cal['cell'].endswith('kivi')
 names=['24','42']if ext else['12','21']
 gain={}
 for label in names:
    pair=cal['tables'][sc+'_'+label]['best']['g']
    for t,b in enumerate(label):gain[t,int(b)]=pair[t]
 assert len(gain)==4
 return gain
def self22(cal):return cal['tables']['GLOBAL_22']['best']['g']
def fixed22(tab):return tuple(tab[t,2]for t in (0,1))
def baseline(p):return [[16,16]]*len(p.full)
class Read:
 def __init__(self,bk,cal):
    self.b=bk;self.pl=bk.pl;self.p=bk.p;self.cal=cal;ex=bk.co=='kivi'
    self.fits={s:policy(cal,s)for s in (('ALL',)if ex else ('GLOBAL','ALL'))}
    self.fit11=rd(fileok(A/'layouts'/self.b.cell/'calibration.json',LOCK[self.b.cell]['table']))['all'] if not ex else rd(fileok(A/'layouts'/(bk.tag+'_rot')/'calibration.json',LOCK[bk.tag+'_rot']['table']))['all']
 def low(self,n):return self.b.restored(n)
 def components(self,n,t,sc='GLOBAL'):
    if t=='B':return self.p.full
    if t=='L':return self.low(n)
    if t=='G':return self.b.restored(n,'FIX','10')
    if t=='P':return self.b.restored(n,self.fits[sc],'10',sc)
    raise ValueError(t)
 def geo(self,caps,out,hist):
    if self.b.co=='kivi':return {}
    records={}
    for n in core_names(self.pl):
        if n in ('11','22'):continue
        plan=self.pl['layouts'][n]
        group=None if len(n)==2 else int(n.split('_')[1][1:])
        idx=self.b.g if group is None else self.pl['groups'][group]
        b=plan[idx[0]];gains=tuple(self.fits['GLOBAL'][t,b[t]]for t in (0,1))
        mat=self.b.get(n)
        def get(mask,fix=False):
            return {i:tuple(mat.col(i,t,(c.mult(b[t],mat.cols[i][t][-2])if fix else gains[t]) if mask[t]=='1' else 1.)for t in range(2))for i in idx}
        pkt={'00':get('00'),'11':get('11')}
        if self.b.co=='rot'and (group is None or b==[1,2]):pkt['G']=get('10',True)
        z=geo12.collect(self.p,caps,self.pl,n,pkt,gains,codec=self.b.co,j=self.p.j,dest=out/(n+'.npz'),
            archive_sha=mat.meta['sha'],histories=hist,C=self.fit11['C'])
        records[n]=z
        self.b.clearfiles()
    return records
 def receipt(self,n):
    if n=='BF':return dict(sha=self.b.bf['sha'],bytes=self.b.bf['bytes'])
    v=self.b.infos[n]
    return dict(sha=v['sha'],bytes=v['bytes'])
 def route(self,r):
    pl=self.pl;b=self.b;n=gname(r['layout'],r['group']);g=int(r['group'])if r['group']!='-'else None
    sc=r['scope'];panel=r['panel'];read=r['decoder'];bg=r['background'];mask=r['mask']
    ft=self.fits[sc];truth=self.p.full
    sources=pl['groups'][g] if g is not None else b.g
    donor=r['donor'];impl=r['impl']
    act=None;shift='0';sig=None;extra={};method='native'
    if n=='BF':
        pack=truth;bits=baseline(self.p)
    elif panel in ('A','A22','X'):
        if read in ('IP','NORM','IPboth'):
            n=n+'_'+read;pack=self.low(n)
        elif read in ('C','ORACLE','ZERO'):
            pack=self.low(n);shift=read;method='mask'
        elif read=='22self':
            pack=b.restored(n,self22(self.cal))
        elif read in ('CONST1','CONST12','FIX'):
            pack=b.restored(n,'FIX',mask,sc,g if read=='CONST1'else None)
        elif read in ('stress','soloK','soloV'):
            table=self.cal['tables']['GLOBAL_'+n][read]
            pack=b.restored(n,table['g'],mask)
        elif read=='target':pack=b.restored(n,ft,mask,sc,g)
        else:
            assert read=='FIT'
            pack=b.restored(n,ft,mask,sc)
        bits=b.infos[n]['layout']
    elif panel in ('B','V'):
        group=pl['groups'][g];vtest=panel=='V'
        kk=self.low(n)
        if bg=='RAW':pack=self.low('22')
        elif bg in ('ISO','CLEAN'):pack=truth.copy()
        else:
            assert bg=='CAL';pack=b.restored('22',self22(self.cal))
        kref=None
        if read=='H':kref=self.low('22')
        if read=='Hc':kref=b.restored('22',self22(self.cal),'10')
        if read=='Kfit':kref=b.restored(n,ft,'10',sc,g)
        if read=='T':kref=truth
        if read=='G':kref=b.restored(n,'FIX','10',sc,g)
        if read=='P':kref=b.restored(n,ft,'10',sc,g)
        if read=='L':kref=kk
        assert kref is not None
        vref=truth if bg=='ISO'else kk
        if vtest and mask=='01':vref=b.restored(n,ft,'01',sc,g)
        for i in group:pack[i]=(kref[i][0],vref[i][1])
        # Source selection in the mixed block is a diagnostic, not charged as the raw low file.
        extra=dict(mixed=True,target=group,reference_k=read,other='BF'if bg in ('ISO','CLEAN')else'22',
                   low_reference_payloads=[b.rates[n]['columns'][2*i][3]for i in group],uses_original=bg in ('ISO','CLEAN')or read=='T')
        bits=b.infos[n]['layout']
    elif panel in ('C1','C2'):
        assert b.co=='rot'
        if panel=='C1':
            packs={'L':b.restored(n,ft,'01'),'G':b.restored(n,ft,'11')}
        else:
            packs={'L':self.low(n),'G':b.restored(n,'FIX','10',sc,g)}
            if donor[0]=='B':packs['B']=truth
        if panel=='C2':assert all(u[0]is v[0]for i,(u,v)in enumerate(zip(packs['L'],packs['G']))if i not in sources)
        pack=packs[donor[1]];bits=b.infos[n]['layout']
        assert all(u[1]is v[1]for u,v in zip(packs['L'],packs['G']))
        act=mech.make(self.p,sources,donor,impl,panel,packs,name(r))
        extra=dict(uses_original=donor[0]=='B',target=sources)
        method='hook'
    elif panel in ('D','S'):
        packs={'L':self.low(n),'G':b.restored(n,'FIX','10',sc,g),'B':truth}
        if panel=='D':
            pack=truth;bits=baseline(self.p)
            if donor!='F':
                act=mech.make(self.p,sources,donor,impl,panel,packs,name(r));method='hook'
        else:
            pack=packs['L']if impl=='switch'else packs['G']
            bits=b.infos[n]['layout']
            act=mech.make(self.p,sources,mask,impl,panel,packs,name(r));method='hook'
            assert list(act.target)==[14,19,24,29,34]
        extra=dict(uses_original=panel=='D',target=sources)
    else:raise ValueError(panel)
    # Tag identity for exact dedup: component digests include the decoded gain, never raw pointer identity on its own.
    names={};disp=[]
    for i,pair in enumerate(pack):
        keys=[]
        for t,z in enumerate(pair):
            if z is truth[i][t]:keys.append('BF');continue
            k=b.back.get(id(z))
            if k is None:
                b.back.update((id(v),m)for m,v in b.memo.items())
                k=b.back[id(z)]
            assert b.memo[k] is z and k[1]==i and k[2]==t
            keys.append([k[0],k[-1]])
        disp.append(keys)
    f=self.receipt(n);trace=key(disp)
    if panel in ('B','V','D','S'):
        extra.update(blocks=disp,target_columns=[disp[k]for k in sources])
        if panel in ('D','S'):extra.update(L_G_Ksha=[[b.rates[n]['columns'][2*i][3],c.mult(1,pack[i][0].shape[-1])] for i in sources])
    sig=(trace,f['sha'],method,shift,key(bits)) if method!='hook' else ('hook',name(r))
    return SimpleNamespace(pack=pack,bits=bits,act=act,method=method,shift=shift,signature=sig,receipt=dict(**f,**extra,effective_blocks=trace,method=method,shift=shift))
