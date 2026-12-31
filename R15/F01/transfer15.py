"""R15 geometry transfer and E4B path checks. Read approved numeric JSON only.
python -B transfer15.py           # public/{E,Q}_cal.json and public/new{E,Q}/000..095.json
python -B transfer15.py --test    # fabricated inputs only; no files read or written
"""
from pathlib import Path
from statistics import fmean,median
from collections import Counter
import hashlib,math,json,os,sys

Z=Path(__file__).resolve().parent
PUB=Z/'public'
VIEWS=('actual','unit')
E_ACT=('GL','GG')
Q_ACT=('raw','half','full')
QM=('R','RV','RAV','KLpos')
LAY=(5,11,17,23,29,35,41)
OWN=(5,11,17,23,23,23,23)
SW=('000','001','010','011','100','101','110','111')
EPS=1e-9
N=96

def check(ok,msg):
    if not ok:raise ValueError('transfer15: '+msg)
def close(x,y):
    check(math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10),'aggregate drift')
def read(p):
    check(p.resolve(strict=True)==p and p.is_file() and p.is_relative_to(PUB),'redirect')
    b=p.read_bytes()
    return json.loads(b),hashlib.sha256(b).hexdigest()
def atomic(file,b):
    check(file.resolve()==file and file.is_relative_to(Z),'output path')
    raw=b.encode('utf-8')
    if file.exists():
        check(file.read_bytes()==raw,'existing '+file.name+' differs')
        return
    tmp=file.with_name(file.name+f'.{os.getpid()}.tmp')
    with tmp.open('xb')as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.link(tmp,file);tmp.unlink()
def summary(xs):
    x=list(xs)
    if not x:return dict(n=0)
    check(all(math.isfinite(v)for v in x),'nonfinite measure')
    up=sum(v>EPS for v in x);down=sum(v<-EPS for v in x)
    return dict(n=len(x),mean=fmean(x),median=median(x),positive=up,negative=down,tied=len(x)-up-down,
                absmean=fmean(abs(v)for v in x),min=min(x),max=max(x),
                drop_high=fmean(sorted(x)[:-1]) if len(x)>1 else None,drop_low=fmean(sorted(x)[1:]) if len(x)>1 else None)
def difference(x,y):
    check(len(x)==len(y)>0,'pair coverage')
    return dict(left=fmean(x),right=fmean(y),delta=summary(v-u for u,v in zip(x,y)))
def winner(values,menu):
    low=min(values[a] for a in menu)
    return next(a for a in menu if values[a]<=low+EPS)
def selected(values,menu,locked=None):
    means={a:fmean(values[a])for a in menu}
    picked=winner(means,menu)
    ans=dict(mean=means,descriptive_argmin=picked)
    if locked is not None:
        check(locked in menu,'CAL choice outside menu')
        ans.update(CAL=locked,retained=picked==locked)
    return ans
def Eone(view):
    rows=view['rows'];actual=view['means']
    check(tuple(r['l']for r in rows)==LAY and tuple(r['o'] for r in rows)==OWN,'E4B layer map')
    out={}
    for wt in ['owner','reader']:
        vals={}
        for k in ('pre','joint','post','R','RV','postRV','position','slope','radial','post_radial','direction','post_direction'):
            vals[k]={}
            for action in ('LL','LG','GL','GG'):
                def value(r):
                    if k in ('position','slope'):return r['inputs'][action[-1]][k]
                    return r['views'][action][k]
                if wt=='owner':
                    x=fmean(fmean(value(r)for r in rows if r['o']==src)for src in (5,11,17,23))
                    if k in ('pre','joint','post','R','RV','postRV') or (k in ('position','slope') and action in E_ACT):
                        close(x,actual[k][action])
                else:x=fmean(value(r)for r in rows)
                vals[k][action]=x
        out[wt]=vals
    check(max(abs(r['half_mass_error']) for r in rows)<1e-9,'E4B common mass control')
    return out

def ecalibration(c):
    check(c['model']=='E' and len(c['rows'])==12 and sorted(x['j']for x in c['rows'])==list(range(12)),'E CAL keys')
    keep={}
    for bg in VIEWS:
        vals=[Eone(x['data'][bg])['owner'] for x in c['rows']]
        keep[bg]={}
        for k,expected in c['summary'][bg].items():
            if k in vals[0]:
                means={a:fmean(r[k][a] for r in vals) for a in E_ACT}
            else:
                src=k.replace('median_','')
                reduce=median if k=='median_KL1' else fmean
                means={a:reduce(x['data'][bg]['means'][src][a]for x in c['rows'])for a in E_ACT}
            for a in E_ACT:close(means[a],expected[a])
            choose=winner(means,E_ACT)
            check(choose==c['choices'][bg][k],'E CAL decision')
            keep[bg][k]=dict(choice=choose,cal_mean=means)
    check(c['choice']==keep['actual']['joint']['choice'],'E primary')
    return keep

def qcalibration(c):
    check(c['model']=='Q' and tuple(c['menu'])==Q_ACT and c['tie']==EPS,'Q CAL menu')
    check(len(c['rows'])==336 and {(r['layer'],r['j']) for r in c['rows']}=={(i,j)for i in range(28)for j in range(12)},'Q folds')
    check(0<=c['t_equal']<=1,'Q historical match')
    keep={}
    for bg in VIEWS:
        keep[bg]={}
        for k in QM:
            means={a:fmean(r[bg][a][k] for r in c['rows'])for a in (*Q_ACT,'equal')}
            for a in means:close(means[a],c['errors'][bg][k][a])
            choose=winner(means,Q_ACT)
            check(c['choices'][bg][k]==choose,'Q CAL choice')
            keep[bg][k]=dict(choice=choose,cal_mean=means)
    return keep

def geomE(c,rows):
    saved=ecalibration(c)
    out={'CAL':saved}
    data={bg:[Eone(r['geom'][bg]) for r in rows]for bg in VIEWS}
    for bg in VIEWS:
        samples=data[bg]
        table={}
        for wt in ('owner','reader'):
            comp={}
            for k in samples[0][wt]:
                arms={a:[m[wt][k][a]for m in samples]for a in ['LL','LG','GL','GG']}
                l=difference(arms['LL'],arms['LG'])
                g=difference(arms['GL'],arms['GG'])
                inter=[v-w-x+y for v,w,x,y in zip(arms['GG'],arms['GL'],arms['LG'],arms['LL'])]
                rec=dict(LL_LG=l,GL_GG=g,interaction=summary(inter),
                         sign_flips=sum((z-y)*(b-a)<0 for z,y,b,a in zip(arms['GG'],arms['GL'],arms['LG'],arms['LL'])))
                if k in ('joint','post','pre','R','RV','postRV','position'):
                    lock=saved[bg][k]['choice'] if wt=='owner' else None
                    rec['choice']=selected(arms,E_ACT,lock)
                comp[k]=rec
            for target in ('joint','RV'):
                after='post' if target=='joint' else 'postRV'
                def diff(m,k):return m[wt][k]['GG']-m[wt][k]['GL']
                a=[diff(m,target)for m in samples];b=[diff(m,after)for m in samples]
                comp[target+'_change_after_norm']={
                    'reversed':sum(v*w<0 for v,w in zip(a,b)),
                    'to_gg':sum(v>EPS and w<-EPS for v,w in zip(a,b)),
                    'to_gl':sum(v<-EPS and w>EPS for v,w in zip(a,b))}
            table[wt]=comp
        table['by_layer']={}
        for k in ('joint','post','R','RV','postRV'):
            table['by_layer'][k]={}
            for li,i in enumerate(LAY):
                val=[r['geom'][bg]['rows'][li]['views'] for r in rows]
                table['by_layer'][k][str(i)]={p:summary(z[p+'G'][k]-z[p+'L'][k]for z in val)for p in ('L','G')}
        table['half_mass_control_max']=max(abs(y['half_mass_error']) for r in rows for y in r['geom'][bg]['rows'])
        table['predicted_geometry']=bool(table['owner']['joint']['LL_LG']['delta']['mean'] < -EPS and
                                         table['owner']['joint']['GL_GG']['delta']['mean'] > EPS)
        out[bg]=table
    out['max_position_change_across_V']=max(abs(v['owner']['position'][k]-w['owner']['position'][k]) for v,w in zip(data['unit'],data['actual']) for k in E_ACT)
    check(out['max_position_change_across_V']<1e-9,'E position drift at fixed V-only switch')
    return out

def geomQ(c,rows):
    saved=qcalibration(c)
    eq=c['t_equal']
    out=dict(t_equal=eq,CAL=saved)
    max_kl_drift=0.
    for bg in VIEWS:
        layercheck=0.
        samples=[]
        for page in rows:
            frame=page['geom'][bg]
            check(len(frame['rows'])==28,'Q layer count')
            means={}
            for k in QM:
                means[k]={}
                for a in (*Q_ACT,'equal'):
                    val=fmean(r[a][k] for r in frame['rows'])
                    close(val,frame['means'][k][a])
                    means[k][a]=val
            for i,r in enumerate(frame['rows']):
                if bg=='unit':
                    for a in (*Q_ACT,'equal'):
                        max_kl_drift=max(max_kl_drift,abs(r[a]['KLpos']-page['geom']['actual']['rows'][i][a]['KLpos']))
                # Equal uses a frozen t. Check against interpolation on that exact dev state.
                for k in ('R','RV','RAV'):
                    a,b,e=(r[s][k]for s in Q_ACT)
                    c2=2*(a+e-2*b)
                    pred=a+(e-a-c2)*eq+c2*eq*eq
                    layercheck=max(layercheck,abs(pred-r['equal'][k])/(1+abs(pred)))
            samples.append(means)
        check(layercheck<1e-9,'Q interpolation')
        metrics={}
        for k in QM:
            vs={a:[s[k][a]for s in samples]for a in (*Q_ACT,'equal')}
            metrics[k]=dict(choice=selected(vs,Q_ACT,saved[bg][k]['choice']),
                          half_full=difference(vs['half'],vs['full']),equal_full=difference(vs['equal'],vs['full']))
        picks={k:saved[bg][k]['choice']for k in QM}
        out[bg]=dict(metrics=metrics,interpolation_error=layercheck,
            transfer_agrees=all(metrics[k]['choice']['retained']for k in ['R','RV']),
            cal_disagree=picks['R']!=picks['RV'],
            dev_disagree=metrics['R']['choice']['descriptive_argmin']!=metrics['RV']['choice']['descriptive_argmin'],
            conditional_selection_bias={k:difference([s[k][picks['R']]for s in samples],[s[k][picks['RV']]for s in samples])for k in QM})
    out['max_KLpos_change_across_V']=float(max_kl_drift)
    check(max_kl_drift<1e-9,'Q position drift')
    return out

def gridtest(g):
    require=g['arms']
    check(set(require)==set(SW),'grid arms')
    check(len(g['controls'])==2 and all(cnt>0 and diff==0 for cnt,diff in g['controls']),'late past zero')
    left,right=require['000'],require['111']
    check(left['winner']==('both'if g['same']else 'L') and right['winner']==('both' if g['same'] else 'G'),'first/split endpoint')
    close(left['gap'],left['margin'])
    for x in require.values():
        check(x['gap']>=0,'negative top-two gap')
        if g['same']:
            check(x['winner'] in ('both','other') and x['fork_margin']==0.,'shared first identity')
        else:
            check(x['winner'] in ('L','G','other'),'different endpoint identity')
            if x['winner']=='L':check(x['fork_margin']<=EPS,'L gap sign')
            if x['winner']=='G':check(x['fork_margin']>=-EPS,'G gap sign')
    return g

def effects(g,k):
    a,b,c,d,e,f,u,h=(g['arms'][i][k] for i in SW)
    # 000 001 010 011 100 101 110 111. A is first bit.
    v=dict(A=e-a,B=c-a,C=b-a,AB=u-e-c+a,AC=f-e-b+a,BC=d-c-b+a,
           ABC=h-u-f-d+e+c+b-a,AC_B1=h-u-d+c,total=h-a)
    close(v['total'],sum(v[t]for t in ['A','B','C','AB','AC','BC','ABC']))
    close(v['AC_B1']-v['AC'],v['ABC'])
    return v
def grids(arr):
    action=[v for v in arr if not v['same']]
    base=dict(n=len(arr),distinct=len(action),cells={},tests={})
    for k in SW:
        a=[g['arms'][k]for g in arr]
        base['cells'][k]=dict(winners=dict(Counter(v['winner']for v in a)),
                              same_top=sum(v['same_top']for v in a),tied=sum(v['gap']<=EPS for v in a))
    for name,subset in [('margin',arr),('fork_margin',action)]:
        comp=[effects(x,name)for x in subset]
        base[name]={k:summary(v[k] for v in comp)for k in comp[0]} if comp else {}
    for key,only,without in [('A','100','011'),('B','010','101'),('C','001','110')]:
        def test(aa):
            p=[g['arms'][only]['winner']=='G' for g in aa]
            q=[g['arms'][without]['winner']!='G' for g in aa]
            return dict(n=len(aa),sufficient=sum(p),necessary=sum(q),both=sum(i and j for i,j in zip(p,q)))
        subset=[g for g in action if all(g['arms'][arm]['gap']>EPS for arm in ('000','111',only,without))]
        base['tests'][key]=dict(argmax=test(action),no_relevant_tie=test(subset))
    base['any_third']=sum(any(v['winner']=='other' for v in g['arms'].values())for g in action)
    base['any_tie']=sum(any(v['gap']<=EPS for v in g['arms'].values())for g in action)
    base['third_despite_positive']=sum(any(v['winner']=='other' and v['fork_margin']>EPS for v in g['arms'].values())for g in action)
    return base

def traceE(rows):
    first=[];fork=[];at_first=[];later=[]
    for r in rows:
        g=gridtest(r['first']);s=r['split'];k=r['fork']
        check(g['prefix_length']==0 and g['same']==(k!=0),'prompt binding')
        first.append(g)
        if k is None:
            check(s is None,'unexpected split');continue
        check(type(k)is int and 0<=k<24 and s['prefix_length']==k and not s['same'],'split step')
        fork.append(gridtest(s))
        if k==0:
            check(s==g,'duplicate first');at_first.append(s)
        else:later.append(s)
    unique=first+later
    return dict(pages=len(rows),fork_n=len(fork),first_n=len(at_first),later_n=len(later),
        histogram=dict(Counter(str(r['fork']) for r in rows)),
        distinct_queries=len(unique),controls=len(unique)*2,
        edited_min=min(v[0] for g in unique for v in g['controls']),max_logit_change=max(v[1]for g in unique for v in g['controls']),
        first=grids(first),split=grids(fork),at_first=grids(at_first),later=grids(later))

def score_free(rows,tag):
    result={}
    for bg,prefix in [('actual',''),('unit','unit_')]:
        a,b=(('GL','GG') if tag=='E' else ('half','full'))
        # Some auxiliary forward variants can be absent from the locked arm menu.
        if any(prefix+k not in row['arms'] for row in rows for k in (a,b)):
            result[bg]=dict(available=False)
            continue
        x,y=([r['arms'][prefix+k]for r in rows]for k in (a,b))
        z=dict(available=True,ordered_pair=[prefix+a,prefix+b],
               KL1=difference([w['KL1']for w in x],[w['KL1']for w in y]))
        for k in ['bern','tail','p','top_margin','agrees']:
            z[k]=difference([float(w['diagnostic'][k])for w in x],[float(w['diagnostic'][k])for w in y])
        for k in ['same1','same2','cut1','cut2']:
            z[k]=difference([float(w[k])for w in x],[float(w[k])for w in y])
        z['max_kl_identity_error']=max(abs(w['KL1']-w['diagnostic']['bern']-w['diagnostic']['tail'])for w in x+y)
        check(z['max_kl_identity_error']<1e-7,'KL split drift')
        if tag=='Q':
            k=[v[prefix+'fork']for v in rows]
            z['different_first_answer']=sum(v is not None for v in k)
            z['different_first_token']=sum(v==0 for v in k)
        result[bg]=z
    return result

def run(er,qr,ec,qc):
    check(len(er)==len(qr)>0,'pair count')
    for m,rows in [('E',er),('Q',qr)]:
        for i,r in enumerate(rows):
            check(r['j']==i and r['model']==m,'page order')
        check(len({v['lock']for v in rows})==1,'lock drift within model')
    check(all(a['input']==b['input']for a,b in zip(er,qr)),'cross-model identity')
    check(len({v['input'] for v in er})==len(er),'repeated input')
    return dict(schema='R15_transfer_v1',n=len(er),summary_only=True,epsilon=EPS,
            E=geomE(ec,er),Q=geomQ(qc,qr),paths=traceE(er),
            first_word={m:score_free(rows,m) for m,rows in [('E',er),('Q',qr)]})
def actual():
    records={};cal={};sources={}
    for m in ('E','Q'):
        f=PUB/(m+'_cal.json')
        cal[m],sources[f.name]=read(f)
        data=[]
        for j in range(N):
            name=f'new{m}/{j:03d}.json'
            entry,sources[name]=read(PUB/name)
            data.append(entry)
        records[m]=data
    result=run(records['E'],records['Q'],cal['E'],cal['Q'])
    result.update(input_sha256=sources,model_locks={k:v[0]['lock']for k,v in records.items()})
    return result
def report(d):
    n=d['n'];p=d['paths'];q=d['Q']
    def ok(v):return '保持' if v else '改变'
    def choose(x):return x['CAL']+' → '+x['descriptive_argmin']
    def num(v):return f'{v:+.6f}'
    a=d['E']['actual']['owner']['joint']
    lines=['# 新开发材料的读出几何与路径复核','',
        f"固定 {n} 份父文档。E4B 实际 V 背景的 GL/GG 联合误差最低读法从校准的 {a['choice']['CAL']} 到新页的 {a['choice']['descriptive_argmin']}。Qwen 实际背景下单侧和联合两套选择在新页{'都保持' if q['actual']['transfer_agrees'] else '至少一项改变'}。新页极小值只检查排序，不能用来重选已锁读法。这里不读取任务答案或分数，任务效用需另查自由生成评分。",
        '', '## Gemma 4 E4B','',
        '第一问预测首词前，教师前缀状态固定。L 表示原默认 K 的总量或图内分配规则，G 表示校准 K 的对应规则。第一个字母给出视觉总量，第二个字母给出图内分配。每个物理源先平均它的全部读层，再让 5、11、17、23 四个源等权。表内给出损失差，正数表示图内 G 更差。位置 KL 与它的局部逆温度导数分开记录，导数不作选型建议。','',
        '| V 背景 | 指标 | LG−LL | GG−GL | GG 损失较高页数 | 总量 G 下校准 → 新页最低 |',
        '|---|---|---:|---:|---:|---|']
    for bg,name in [('actual','校准'),('unit','单位')]:
        for k,desc in [('position','位置 KL'),('R','同 V 同总量'),('RV','原 V 同总量'),('joint','原 V 原总量，投影后'),('post','原 V 原总量，RMSNorm 后'),('postRV','原 V 同总量，RMSNorm 后')]:
            x=d['E'][bg]['owner'][k]
            l,g=x['LL_LG']['delta'],x['GL_GG']['delta']
            lines.append(f"| {name} | {desc} | {num(l['mean'])} | {num(g['mean'])} | {g['positive']}/{n} | {choose(x['choice'])} |")
    for bg,name in [('actual','实际校准'),('unit','单位倍率')]:
        e=d['E'][bg];o=e['owner']
        lines.extend(['',f"{name} V 下，按物理源等权，原 V 原总量的 GL/GG 排序在归一化前后翻转 {o['joint_change_after_norm']['reversed']}/{n} 页。按七个读层等权时，归一化前后 GG−GL 分别是 {num(e['reader']['joint']['GL_GG']['delta']['mean'])} 和 {num(e['reader']['post']['GL_GG']['delta']['mean'])}。两层量纲不同，不能把数值之比当作放大倍数。低总量背景偏好图内 G、高总量背景偏好图内 L 的历史排序预期，{'在均值上成立' if e['predicted_geometry'] else '在均值上未成立'}。"])
    lines.extend(['','## Qwen2.5-VL-7B','',
       '同一原生低位查询，实际与单位增益两视图复用相同图内概率、分区总量和正归一化尺度。R 为原始 K 读取本臂解码 V，RV 换成原始 V，RAV 再换原始总量。沿用三档候选 raw、half、full。“匹配”用历史校准得到的固定点，不参加排名。表内“整−半”“整−匹配”均为损失差，负数有利于整步。','',
       '| V 背景 | 指标 | 校准 → 新页最低 | 新页原生 | 新页半步 | 新页整步 | 整−半 | 整步优于半步页数 | 整−匹配 |',
       '|---|---|---|---:|---:|---:|---:|---:|---:|'])
    for bg,name in [('actual','校准'),('unit','单位')]:
        for k in QM:
            z=q[bg]['metrics'][k]
            m=z['choice']['mean'];u=z['half_full']['delta'];v=z['equal_full']['delta']
            lines.append(f"| {name} | {k} | {choose(z['choice'])} | {m['raw']:.6f} | {m['half']:.6f} | {m['full']:.6f} | {num(u['mean'])} | {u['negative']}/{n} | {num(v['mean'])} |")
    lines.extend(['',f"在历史校准上选定匹配点 t={q['t_equal']:.7f}，实际 V 下新材料同 V 的整步减匹配点为 {num(q['actual']['metrics']['R']['equal_full']['delta']['mean'])}。新页没有调整 t。完整 Q 读出表另列两套规则选中的动作在对方目标下的损失变化。",
        '', '## E4B 八格与晚层前文负对照','',
        f"首问两臂生成在 {p['fork_n']}/{n} 页分叉，{p['first_n']} 页从首词起分叉，另 {p['later_n']} 页在已有相同词元之后分叉。此前旧材料的 16/48 是事后描述，不能直接当作新材料的总体率。{p['distinct_queries']} 个唯一位置分别用两个端点核查前文晚层，共 {p['controls']} 次，每次至少改变 {p['edited_min']} 个前文读出元素，当前全词表最大绝对差 {p['max_logit_change']:.3g}。",
        '', 'A 干预当前预测位置之前的早期读层，B 干预当前早期读取，C 干预当前晚期读取。只在两臂首次分叉处，以 GG 首选为比较对象。单开该位即重现 GG 词为“单开”；从 111 关闭该位后失去 GG 词为“关闭失去”。这些计数描述给定背景的一次选择，不代表该词正确或整答恢复。','',
        '| 开关 | 单开 | 关闭失去 | 兼有 / 分叉页 | 排除相关并列后兼有 / 可判 |',
        '|---|---:|---:|---:|---:|'])
    for k,h in p['split']['tests'].items():
        v=h['argmax'];u=h['no_relevant_tie']
        lines.append(f"| {k} | {v['sufficient']} | {v['necessary']} | {v['both']}/{v['n']} | {u['both']}/{u['n']} |")
    x=p['first']['margin']
    lines.extend(['',f"对全体 {n} 页按 GL 基准首词前两名固定词对，111−000 平均变化为 {num(x['total']['mean'])} logit，平均绝对变化 {x['total']['absmean']:.6f}。A、B、C 单开分别 {num(x['A']['mean'])}、{num(x['B']['mean'])}、{num(x['C']['mean'])}。B 关闭时 A×C 的平均交互为 {num(x['AC']['mean'])}，B 开启时为 {num(x['AC_B1']['mean'])}。另在首次分叉位置，{p['split']['any_third']} 页有第三词胜出，{p['split']['any_tie']} 页有并列。分叉词对使用了结局，只作解释。",
        '', '数值见 [完整转移统计](public/transfer.json)。用 python -B transfer15.py 验证全部匿名输入、聚合和结果。'])
    return '\n'.join(lines)+'\n'

def test():
    # Synthetic records are only held in memory.
    def fake_E():
        rows=[]
        for i,o in zip(LAY,OWN):
            v={}
            for arm in ('LL','LG','GL','GG'):
                val=dict(LL=2,LG=1,GL=1,GG=2)[arm]
                v[arm]={k:float(val)for k in ('joint','post','R','RV','postRV','pre','radial','direction','post_radial','post_direction')}
            g={'l':i,'o':o,'views':v,'half_mass_error':0.,
               'inputs':{k:{'position':0.1,'slope':-0.1} for k in ('G','L')}}
            rows.append(g)
        means={k:{arm:rows[0]['views'][arm][k]for arm in v}for k in ('joint','post','R','RV','postRV','pre')}
        for k in ('position','slope'):means[k]={a:rows[0]['inputs'][a[-1]][k] for a in E_ACT}
        means['KL1']=dict(GL=.25,GG=.5)
        means['sequence']=dict(GL=0.,GG=1.)
        return {'rows':rows,'means':means}
    def fake_Q():
        vals={k:dict(R=x*x,RV=(1.-x)**2,RAV=(1.-x)**2,KLpos=x) for k,x in zip(['raw','half','full','equal'],[0.,.5,1.,.25])}
        return dict(rows=[vals for _ in range(28)],means={k:{name:t[k]for name,t in vals.items()} for k in QM})
    qgeom={view:fake_Q() for view in VIEWS}
    egeom={view:fake_E() for view in VIEWS}
    qcal=dict(model='Q',t_equal=.25,menu=list(Q_ACT),tie=EPS,
             rows=[dict(j=j,layer=i,actual=qgeom['actual']['rows'][i],unit=qgeom['unit']['rows'][i]) for j in range(12) for i in range(28)],
             errors={bg:qgeom[bg]['means']for bg in VIEWS},
             choices={bg:dict(R='raw',RV='full',RAV='full',KLpos='raw')for bg in VIEWS})
    ecal=dict(model='E',rows=[dict(j=j,data=egeom)for j in range(12)],
           summary={bg:dict(egeom[bg]['means'],median_KL1=egeom[bg]['means']['KL1'])for bg in VIEWS},choice='GL')
    ecal['choices']={bg:{k:'GL'for k in ecal['summary'][bg]}for bg in VIEWS}
    def artificial_grid(agree,step):
        sel={}
        for h in SW:
            same=h[-1]=='0' or agree
            sel[h]=dict(same_top=same,margin=1. if same else -1.,winner='both' if agree else 'L' if same else 'G',
                        fork_margin=0. if agree else -1. if same else 1.,gap=1.)
        return dict(arms=sel,same=agree,prefix_length=step,controls=[[100,0.],[100,0.]])
    f0=artificial_grid(False,0);f1=artificial_grid(True,0);f2=artificial_grid(False,1)
    def arms(names):
        return {s:dict(KL1=1.,diagnostic=dict(bern=.25,tail=.75,p=.1,top_margin=1.,agrees=True),
                  same1=True,same2=True,cut1=0,cut2=0) for s in names}
    er=[dict(j=j,model='E',lock='E',input=j,arms=arms(['GL','GG','unit_GL','unit_GG']),geom=egeom,
             first=f0 if j==0 else f1,split=f0 if j==0 else f2 if j==1 else None,fork=j if j<2 else None)for j in range(3)]
    qr=[dict(j=j,model='Q',lock='Q',input=j,arms=arms(['half','full','unit_half','unit_full']),geom=qgeom,
             fork=None,unit_fork=None)for j in range(3)]
    res=run(er,qr,ecal,qcal)
    check(res['E']['actual']['predicted_geometry'] and res['Q']['actual']['transfer_agrees'],'synthetic choices')
    check(res['paths']['split']['tests']['C']['argmax']['both']==2 and res['paths']['controls']==8,'synthetic path counts')
    check(res['paths']['first']['margin']['AC']['mean']==0.,'synthetic interaction')
    check(len(report(res))>1500,'report failed')
    json.dumps(res,allow_nan=False)
    f2['controls'][0][1]=.25
    try:traceE(er)
    except ValueError:pass
    else:raise AssertionError('late-null violation not detected')
    print('PASS synthetic only: both aggregate metrics, choices, interpolation, 8-way contrasts, negative control rejection')
if __name__=='__main__':
    if sys.argv[1:]==['--test']:test()
    elif len(sys.argv)==1:
        result=actual()
        raw=json.dumps(result,allow_nan=False,ensure_ascii=False,indent=1,sort_keys=True)+'\n'
        doc=report(result)
        atomic(PUB/'transfer.json',raw)
        atomic(Z/'transfer.zh.md',doc)
        print('PASS transfer15',result['n'],result['paths']['fork_n'],result['paths']['controls'])
    else:raise SystemExit('usage: python -B transfer15.py [--test]')
