from evidence11 import *
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
A=Path('analysis/main')
V=Path('amendment_01/v2')
D=rd(A/'effective.json');U=D['units'];X=rd('verdict.json')
names={'Q_rot':'Q × ROT','B_rot':'B × ROT','E_rot':'E × ROT','N_rot':'N × ROT','M_rot':'M × ROT','Q_rtn':'Q × RTN','B_rtn':'B × RTN','M_rtn':'M × RTN'}
def read(f):
    with open(f,encoding='utf-8-sig',newline='')as g:return list(csv.DictReader(g))
def at(c,l,g='0',metric='U'):
    u=U[c];s=u['override'].get(l.split('_')[0],False)
    v=u['single'if s else'U']if metric=='U'else u['single_metrics'if s else'metrics'][metric]
    return np.asarray(v[l][g],float)
def groups(c,pan='A150',g='0',what='K',metric='U'):
    return np.array([at(c,pan+'_'+what+str(i),g,metric)for i in range(len(U[c]['groups']))])
def fmt(v):return f'{np.mean(v):.2f}'
def sums(xs):return np.mean(xs,0)
draw=np.random.default_rng(6122911).integers(0,48,(50000,48))
boot=np.bincount((draw+48*np.arange(50000)[:,None]).ravel(),minlength=2400000).reshape(-1,48)/48.
def iv(t):
    if t is None:return '—'
    a,b=np.quantile(boot@t,[.025,.975])
    return f'{np.mean(t):.2f} [{a:.2f}, {b:.2f}]'
def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(map(str,r))+' |'for r in rows])
def diag():
    groupsets={'G':['B_rot','E_rot','N_rot','M_rot'],'Qr':['Q_rot'],'Gr':['B_rtn','M_rtn'],'Qx':['Q_rtn']}
    groupsets.update({k:[k]for k in names})
    rs=[];fork=[];examples=[]
    for c in names:
        for g in U[c]['U']['12']:
            if g not in ['0','IP','C','CONST12','-C','AVG1','ORACLE']:continue
            for n in ('12','21'):
                y=at(c,n,g);k=at(c,n,g,'kl');base=at(c,n);bf=at(c,n,'0','kl')
                cut=(at(c,n,g,'cut1')+at(c,n,g,'cut2'))>0
                fork.append(dict(cell=c,layout=n,reading=g,U=y.mean(),any_cut=int(cut.sum()),kl=k.mean(),
                                zeros=int((y==0).sum()),full=int((y==100).sum()),
                                KL_better_U_worse=int(((k<bf-1e-10)&(y<base-1e-10)).sum()),
                                KL_worse_U_better=int(((k>bf+1e-10)&(y>base+1e-10)).sum())))
                for j in np.where((k-bf)*(y-base)>1e-9)[0]:
                    examples.append(dict(cell=c,layout=n,rule=g,j=int(j),raw_U=base[j],read_U=y[j],raw_KL=bf[j],read_KL=k[j],cut=int(cut[j])))
    for label,cells in groupsets.items():
        def pooled(fn):return sums([fn(c)for c in cells])
        def save(panel,k,v):
            a,b=np.quantile(boot@v,[.025,.975]);rs.append(dict(group=label,panel=panel,key=k,U=np.mean(v),lo=a,hi=b,DEV2=v[:24].mean(),DEV1=v[24:].mean(),nz=int((abs(v)>1.e-10).sum())))
        for p in ['A150','A22']:
            for g in U[cells[0]]['U'][p+'_K0']:
                active=pooled(lambda c:sums(groups(c,p,g)))
                save(p,'mean_'+g,active)
                save(p,'remain_'+g,pooled(lambda c:at(c,p+'_H'))-active)
                save(p,'C_minus_'+g,pooled(lambda c:sums(groups(c,p,'C')))-active)
                if p=='A22':save(p,'K_priority_'+g,pooled(lambda c:sums(groups(c,p,'0','V')))-active)
        if all(c.endswith('_rot')for c in cells):
            save('uniform','I_IP_minus_CONST12',pooled(lambda c:at(c,'21','CONST12')-at(c,'12','CONST12')-at(c,'21','IP')+at(c,'12','IP')))
            save('uniform','12_IP_minus_C',pooled(lambda c:at(c,'12','IP')-at(c,'12','C')))
    out=Path('analysis/diagnostics')
    csvout(out/'sensitivity.csv',rs);csvout(out/'collapse.csv',fork);csvout(out/'kl_conflicts.csv',examples)
def core():
    a=[];b=[];c=[];d=[]
    z={r['cell']:r for r in read('geometry/chain.csv')}
    dep=read(A/'stat11/uniform.csv')
    pin=lambda cell,g:next(s for s in dep if s['population']==cell and s['metric']==g and s['sample']=='DEV')
    for k,lab in names.items():
        opt=U[k];rot=k.endswith('_rot');t=z[k]
        def delta(g):return at(k,'21',g)-at(k,'12',g)
        d0=delta('0')
        for g in (['0','IP','C','CONST12']if rot else ['0','C']):
            diff=d0-delta(g)
            assert abs(delta(g).mean()-float(pin(k,'D_'+g)['mean']))<1e-8
            assert opt['bytes']['12']==opt['bytes']['21']
            a.append([lab,g,format(np.mean(opt['bytes']['12']),',.0f'),fmt(at(k,'12',g)),fmt(at(k,'21',g)),iv(delta(g)),iv(diff)if g!='0'else'—'])
        h=[]
        for route in ['residual','shift']:
            h.append(iv(delta(route+'01')-delta(route+'10'))if rot else '—')
        b.append([lab,round(float(t['dev_vis0']),3),' → '.join(f'{100*float(t[q]):+.2f}'for q in ['dev_dalpha0','dev_dalphaC']),
               ' / '.join(f'{float(t[q]):.2f}'for q in ['E0','EC','E_star']),*h,fmt(sums(groups(k,g='C')-groups(k)))])
        for panel in ['A150','A22']:
            L=LOCAL['cells'][k]['ranking'][panel]['main'];kl=FULL['cells'][k]['ranking'][panel]['kl']
            ids=lambda x:','.join(map(str,x))
            high=at(k,panel+'_H')
            raw=groups(k,panel);cal=groups(k,panel,'C')
            for i,owners in enumerate(opt['groups']):
                mark=''.join(s for key,tg,s in [('R','hi','R↑'),('P','hi','P↑'),('P','lo','P↓')]if i in L[key][tg])
                if i in kl['P']['lo']:mark+=' D↓'
                if L['opposite']:mark+=''.join(' ↔'+str(j)for b0,j in L['opposite']if b0==i)
                c.append([lab,panel,i,ids(owners),int(L['R']['rank_high_first'][i]),int(L['P']['rank_high_first'][i]),int(kl['P']['rank_high_first'][i]),
                         fmt(raw[i]),fmt(cal[i]),fmt(cal[i]-raw[i]),fmt(high-cal[i]),fmt(groups(k,panel,'0','V')[i]-cal[i])if panel=='A22'else'—',mark])
    labels=['四 Gemma 统一交互','B/E 残差 H','B/E 平移 H','Q 统一交互','Gemma ROT 恢复','Q ROT 恢复','B/M RTN 恢复','Q RTN 恢复','外部恢复排序','外部保位排序','反序恢复差','反序剩余差']
    for i,label in enumerate(labels,1):
        t=X['primary'][str(i)]
        d.append([i,label,fmt(t['mean']),'[%.2f, %.2f]'%tuple(t['adjusted']),'%.2f / %.2f'%tuple(t['dev2_dev1']),t['n_nonzero'],'通过'if t['robust']else('反向，未通过'if t['mean']<0 else'区间含零，未通过')])
    return [table(x,y)for x,y in [
      (['条件','读法','平均字节','U12','U21','保 K 优势 D [95%]','优势缩减 I [95%]'],a),
      (['条件','视觉位移','概率偏差变化 pp','E0 / EC / E★','残差 H [95%]','平移 H [95%]','A150 恢复'],b),
      (['条件','面板','组号','物理源','可恢复秩','余损秩','整页余损秩','原始 U','校准 U','恢复','余损','K 优势','预测极值'],c),
      (['编号','检验','效应','同时区间','DEV2 / DEV1','非零页','数值证据'],d)]]
if __name__=='__main__':
    tables=core();diag()
    temp=Path('report_body.zh.md').read_text(encoding='utf8')
    for i,t in enumerate(tables,1):
        key='@@'+str(i)+'@@'
        assert temp.count(key)==1
        temp=temp.replace(key,t)
    with open('report.zh.md','x',encoding='utf8')as f:f.write(temp)
