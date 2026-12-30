"""Deterministic public tables; use only scored parents and already filtered paired statistics."""
import json,sys,csv,gzip,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D/'results';P=R/'primary'
def read(p):
 with open(p,encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def jread(p):return json.loads(p.read_bytes())
def put(p,data):
 with p.open('x',encoding='utf8',newline='\n')as f:f.write(data)
def table(names,records):
 assert all(len(a)==len(names)for a in records)
 return '\n'.join(['| '+' | '.join(names)+' |','|'+'---|'*len(names)]+['| '+' | '.join(map(str,r))+' |'for r in records])
def num(x,n=2):return (f'{float(x):.{n}f}').replace('-','−')
def zero(row):
 return not row.get('active',True)or row.get('active')=='False'
def interval(r,n=2):
 v=float(r['mean']);l,h=(r['lo'],r['hi'])if r.get('lo')not in ('',None) else json.loads(r['ordinary'])
 return f'{num(v,n)} [{num(l,n)}, {num(h,n)}]'+('†'if zero(r)else'')
v=jread(P/'primary.json');rows={r['key']:r for r in read(P/'descriptive.csv')};F={f:z['rows']for f,z in v['families'].items()}
def point(k,n=2):return num(rows[k]['mean'],n)
def pair(k,a,b):return point(k+a)+' / '+point(k+b)
def sumtables():
 first=[];back=[];mech=[];ext=[]
 for unit in ['G','Q','B_rot','E_rot','N_rot','M_rot']:
    k='factor.U.GLOBAL.'+unit+'.'
    def value(metric):return interval(F['FA'][unit+'.'+metric]if unit in ('G','Q')else rows[k+metric])
    first.append([unit.replace('_rot',''),pair(k,'U12_00','U21_00'),pair(k,'U12_11','U21_11'),value('D00'),value('D11'),value('I')])
 labs={'RF_ISO':'只压目标 K 时的改善','RF_RAW':'原始背景下对完整模型的改善','RT_RAW':'原始背景下对匹配参照的改善','ref':'改用完整模型作参照多出的改善','clean':'原始背景减其他源完整背景','cal':'原始背景减其他源校准背景','AH':'相对目标 K2 默认读法','AHc':'相对目标 K2 校准读法'}
 for code,lab in labs.items():
    back.append([lab]+[interval(F['FB'][key+'.'+code],4 if key=='Q'else 3)for key in ('single','shared','Q')])
 for family,metrics in [('FC1',{'K_given_V':'V 已校准后修正 K','phi_a':'视觉总量贡献','phi_m':'图内内容贡献','phi_diff':'总量减内容'}),('FC2',{'GG_LL':'完整增益相对默认','GG_BL':'完整增益相对真实总量＋默认内容','BG_BL':'固定真实总量后换内容','GG_BG':'固定增益内容后换总量'})]:
    for metric,label in metrics.items():
        mech.append([family[1:],label]+[interval(F[family][t+'.'+impl+'.'+metric])for t in ['G','Q']for impl in ['residual','shift']])
 for unit,scope,typ,alias in [('Q_rtn','A22factor','Q · RTN64','单组'),('G_rtn','A22factor','B/M · RTN64','单组'),('B_ext','external','B · KIVI 适配','全源'),('Q_ext','external','Q · KIVI 适配','全源')]:
    k=scope+'.U.'+unit.replace('_ext','_kivi')+'.'
    ext.append([typ,alias,pair(k,'U12_00','U21_00'),pair(k,'U12_11','U21_11'),interval(F['FX'][unit+'.I']),interval(F['FX'][unit+'.G12']), '通过'if v['checks_FX'][unit]else '未通过'])
 return [
 table(['对象','原始 12 / 21','双侧 12 / 21','原始保 K 差','双侧保 K 差','缩减 I'],first),
 table(['CONST1 的全词表 KL 对照','Gemma 单读者','Gemma 多读者','Qwen'],back),
 table(['面板','比较','G 残差','G 平移','Q 残差','Q 平移'],mech),
 table(['对象','范围','原始低 K / 高 K','校准低 K / 高 K','优势缩减 I','低 K 恢复','FX'],ext)]
def numeric_guide():
 d=R/'guide';d.mkdir(exist_ok=True)
 text=['# 复核表 · 还原顺序与强对照','', '每项以 48 份父文档配对。G 为四款 Gemma 等权，Q 为单款 Qwen。以下区间为普通 95% 描述区间，不代替主判决的族内同时区间。† 表示样本常数。','']
 a=[]
 for method in ('factor.U.GLOBAL','factor.U.ALL','factor.U.FIX','alternative.U.soloK','alternative.U.soloV','alternative.U.stress','alternative.U.CONST12','alternative.U.IP','A22factor.U','A22target.U','A22.U.CONST1','A22.U.ORACLE'):
    for group in ('G','Q'):
        k=method+'.'+group+'.'
        a.append([group,method,pair(k,'U12_11','U21_11')if k+'U12_11'in rows else '见原表',interval(rows[k+'D11']),interval(rows[k+'I'])if k+'I'in rows else '—'])
 text.extend([table(['对象','读法代码','低 K / 高 K','保 K 差','原差减此差'],a),'','## 两种还原顺序',''])
 a=[]
 for scope in ('factor.U.GLOBAL','A22factor.U'):
    for unit in ['G','Q','B_rot','E_rot','N_rot','M_rot','B_rtn','M_rtn','Q_rtn','G_rtn']:
        k=scope+'.'+unit+'.'
        a.append([scope.split('.')[0],unit]+[point(k+t,4)for t in ('D00','D10','D01','D11')]+[interval(rows[k+q])for q in ('V_given_K','J_D')])
 text.extend([table(['范围','条件','D00','D10','D01','D11','先 K 后增 V 的差值变化','交互'],a),'','## 六个代表组内的 V1 还原',''])
 a=[]
 for sc in ['CLEAN','RAW']:
    for st in ['single','shared','Q']:
        k='V.U.'+sc+'.'+st+'.'
        a.append([sc,st]+[interval(rows[k+t])for t in ['Vgain_T','Vgain_H','Vgain_Kfit','Vgain_H_minus_T','Vgain_Kfit_minus_T']])
 text.extend([table(['其他来源','来源层级','完整 K','K2 默认','K2 校准','默认 K2 减完整 K','校准 K2 减完整 K'],a),'','## C1 和 C2 的直接端点',''])
 for panel in ['C1','C2']:
    a=[]
    for metric in ('U','nkl'):
        for st in ['G','Q']:
            for m in ['residual','shift']:
                k=panel+'.'+metric+'.'+m+'.'+st+'.'
                for lay in (['_12','_21'] if panel=='C1'else ['']):
                    codes=['LL','GL','LG','GG']+(['BL','BG']if panel=='C2'else[])
                    a.append([st,m,metric,lay.lstrip('_')or'单组']+[point(k+s+lay,4 if metric=='nkl'else 2)for s in codes]+[interval(rows[k+'j'+lay],4 if metric=='nkl'else 2)])
    text.extend([table(['对象','实现','指标','布局']+codes+['交互'],a),''])
 text.extend(['nkl 为负的固定历史首词全词表 KL，单位 nat，越高越好。GL 只换视觉总量，LG 只换图内内容。BL 与 BG 中的 B 代表完整目标 K 的总量。','', '## 校准前后触顶差的来源',''])
 a=[]
 for c in ['B_rot','E_rot','N_rot','M_rot','Q_rot','B_rtn','M_rtn','Q_rtn']:
    for lay in ('12','21'):
        for name in ('','A22.'):
            prefix='endpoints.'+name+lay+'.FIT.'+c+'.cut_part.'
            if prefix+'total' not in rows:continue
            a.append([c,('单组'if name else'统一')+lay]+[point(prefix+q)for q in ['normalized','never_capped','persisted','newly_capped','total']])
 text.extend([table(['条件','范围','解除触顶','始终正常','始终触顶','新增触顶','总增益'],a),'','分组依赖两次生成后的状态，仅作描述。各项分母为全体文档，组内先平均。'])
 put(d/'contrasts.zh.md','\n'.join(text))
if __name__=='__main__':
 tables=sumtables()
 if not (R/'guide/contrasts.zh.md').exists():numeric_guide()
 put(R/'guide'/'four_tables.md','\n\n'.join(tables))
