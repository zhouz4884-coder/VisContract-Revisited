"""Offline audit of Gemma 4 E4B path interventions from de-identified outputs only.
No model, tokenizer, private mapping or question/answer text. Usage: python -B pathstats15.py.
"""
from collections import Counter
from pathlib import Path
import csv,hashlib,json,math,os,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
PUB=ROOT/'public'
FLAGS=('000','001','010','011','100','101','110','111')
OWN=(5,11,17,23,23,23,23)
LAY=(5,11,17,23,29,35,41)
EPS=1.e-9
def require(ok,msg):
    if not ok:
        raise ValueError(msg)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def finite(d):
    if isinstance(d,dict):
        for v in d.values():finite(v)
    elif isinstance(d,list):
        for v in d:finite(v)
    elif isinstance(d,float):
        require(math.isfinite(d),'nonfinite value')
def atomic(path,raw):
    raw=raw.encode('utf-8')
    if path.exists():
        require(path.read_bytes()==raw,'old output differs '+path.name)
        return
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.part')
    with tmp.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()
def stat(v):
    q=np.asarray(v,dtype=float)
    if q.size==0:return {'n':0}
    return dict(n=int(q.size),mean=float(q.mean()),median=float(np.median(q)),min=float(q.min()),max=float(q.max()),
                positive=int((q>EPS).sum()),negative=int((q<-EPS).sum()),zero=int((abs(q)<=EPS).sum()),
                absmean=float(abs(q).mean()))
def paired(a,b):
    d=np.asarray(b)-np.asarray(a)
    if d.size==0:return dict(n=0)
    v=stat(d)
    v.update(GL=float(np.mean(a)),GG=float(np.mean(b)))
    if len(d)==48:
        v.update(by_split=[float(d[:24].mean()),float(d[24:].mean())])
    return v
def read_records(ids):
    result={}
    meta=None
    for j in ids:
        path=PUB/'path1'/f'{j:02d}.json'
        require(path.resolve(strict=True)==path and path.is_file(),'redirect')
        row=json.loads(path.read_bytes())
        finite(row)
        require(row['j']==j and row['orig_verified'] and row['layout_bytes']>0,'old DEV endpoint')
        if meta is None:meta=row['code']
        require(meta==row['code'],'mixed implementations')
        k=row['fork']
        require(row['first']['prefix_length']==0 and row['first']['same']==(k!=0),'first position')
        if k is not None:
            require(type(k)is int and 0<=k<24 and row['split']['prefix_length']==k and not row['split']['same'],'fork')
            require(set(row['force'])=={'GLtoGG','GGtoGL'},'force arm coverage')
            if k==0:require(row['first']==row['split'],'same first split')
        else:
            require('split' not in row and 'force' not in row,'unexpected fork')
            require(row['whole_l_bf']==row['whole_g_bf'],'no-fork BF match')
        result[j]=row
    require(set(meta)=={'path15.py','read15.py','common15.py','geom15.py','design.zh.md'},'unexpected code keys')
    for f,h in meta.items():
        require(digest(ROOT/f)==h,'source mismatch '+f)
    return result
def read_scores(rows):
    f=PUB/'path_scores.csv'
    require(f.resolve(strict=True)==f,'redirect')
    data={j:{} for j in rows}
    with f.open(encoding='utf-8-sig',newline='')as stream:
        for r in csv.DictReader(stream):
            j=int(r['j'])
            require(j in data and r['model']=='E','unexpected score row')
            arm=r['arm'];val=float(r['first'])
            require(arm not in data[j] and 0<=val<=100,'duplicate or out of bounds')
            data[j][arm]=val
    for j,d in data.items():
        empty=rows[j]['fork'] is None
        require(set(d)==({'GL','GG','BF'} if empty else {'GL','GG','BF','GLtoGG','GGtoGL'}),'missing scores')
        if empty:require(d['GL']==d['GG'],'identical sequences scored differently')
        for k,arm in [('whole_l_bf','GL'),('whole_g_bf','GG')]:
            if rows[j][k]:require(d[arm]==d['BF'],'teacher reproduction mismatch')
        for arm,other in [('GLtoGG','GG'),('GGtoGL','GL')]:
            if not empty and rows[j]['force'][arm]['exact_other']:
                require(abs(d[arm]-d[other])<EPS,'exact sequence mismatch')
    return data

def contrasts(grid,key):
    a,b,c,d,e,f,g,h=[grid['arms'][k][key] for k in FLAGS]
    simple=dict(A=e-a,B=c-a,C=b-a)
    second=dict(AB_C0=g-e-c+a,AB_C1=h-f-d+b,AC_B0=f-e-b+a,AC_B1=h-g-d+c,
                BC_A0=d-c-b+a,BC_A1=h-g-f+e)
    abc=h-g-f-d+e+c+b-a
    require(all(abs((second[k+'1']-second[k+'0'])-abc)<=EPS for k in ('AB_C','AC_B','BC_A')),'triple closure')
    require(abs((h-a)-(sum(simple.values())+abc+sum(second[k] for k in ('AB_C0','AC_B0','BC_A0'))))<=EPS,'eight-cell closure')
    return dict(**simple,**second,ABC=abc,total=h-a,C_given_AB=h-g,B_given_AC=h-f,A_given_BC=h-d)
def analyze_grids(arr):
    if not arr:return {'n':0}
    switched=[x for x in arr if not x['same']]
    controls=[]
    for x in arr:
        arms=x['arms'];require(set(arms)==set(FLAGS),'eight-cell coverage')
        require(len(x['controls'])==2,'negative control coverage')
        for count,diff in x['controls']:
            require(count>0 and diff==0,'failed late predecessor null')
            controls.append(count)
        require(arms['000']['winner']==('both' if x['same'] else 'L'),'GL endpoint')
        require(arms['111']['winner']==('both' if x['same'] else 'G'),'GG endpoint')
        require(abs(arms['000']['margin']-arms['000']['gap'])<EPS,'GL first two margins')
        for y in arms.values():
            require(y['gap']>=0,'negative top 2 gap')
            require(y['winner'] in (('both','other') if x['same'] else ('L','G','other')),'winner')
            if y['winner']=='L':require(y['fork_margin']<=EPS,'L sign')
            if y['winner']=='G':require(y['fork_margin']>=-EPS,'G sign')
            if y['winner']=='both':require(abs(y['fork_margin'])<EPS,'same first winner')
    summary=dict(n=len(arr),different=len(switched),controls=len(controls),changed_min=min(controls),
                 changed_max=max(controls),null_maxabs=0.0)
    for field,part in [('margin',arr),('fork_margin',switched)]:
        case=[contrasts(x,field) for x in part]
        summary[field]={k:stat([v[k] for v in case]) for k in case[0]} if case else {}
    summary['cells']={}
    for k in FLAGS:
        s0=[x['arms'][k] for x in arr]
        ss=[x['arms'][k] for x in switched]
        summary['cells'][k]=dict(winner=dict(Counter(x['winner']for x in s0)),
               same_top=sum(x['same_top'] for x in s0),ties=sum(x['gap']<=EPS for x in s0),
               switched_winners=dict(Counter(x['winner']for x in ss)),
               switched_ties=sum(x['gap']<=EPS for x in ss),
               margin=stat([x['margin'] for x in s0]),fork_margin=stat([x['fork_margin'] for x in ss]))
    summary['any_other_switched']=sum(any(c['winner']=='other' for c in g['arms'].values()) for g in switched)
    summary['any_tie_switched']=sum(any(c['gap']<=EPS for c in g['arms'].values()) for g in switched)
    summary['any_other_with_positive_G_minus_L']=sum(any(c['winner']=='other' and c['fork_margin']>EPS for c in g['arms'].values())for g in switched)
    summary['flips_despite_equal_endpoints']=sum(any(c['winner']=='other' for c in g['arms'].values()) for g in arr if g['same'])
    # "sufficient" means a switch by itself recovers the GG first choice;
    # "necessary" means removing only it from 111 loses the GG first choice.
    summary['tests']={}
    for k,c1,c0 in [('A','100','011'),('B','010','101'),('C','001','110')]:
        yes=[g['arms'][c1]['winner']=='G' for g in switched]
        req=[g['arms'][c0]['winner']!='G' for g in switched]
        reliable=[all(g['arms'][z]['gap']>EPS for z in ('000','111',c1,c0)) for g in switched]
        summary['tests'][k]=dict(n=len(yes),sufficient=sum(yes),necessary=sum(req),both=sum(a and b for a,b in zip(yes,req)),
             no_tie_n=sum(reliable),sufficient_no_tie=sum(a and r for a,r in zip(yes,reliable)),
             necessary_no_tie=sum(a and r for a,r in zip(req,reliable)),
             both_no_tie=sum(a and b and r for a,b,r in zip(yes,req,reliable)))
    return summary

def word_report(records):
    if not records:return {'n':0}
    words=[x['word']for x in records]
    err=[]
    for y in words:
        l,g=y['GL'],y['GG']
        require(l['teacher_p']==g['teacher_p'],'teacher not held')
        for a in (l,g):
            err.append(abs(a['KL']-a['bern']-a['tail']))
            require(0<=a['teacher_p']<=1 and 0<=a['p']<=1 and all(a[k]>=-1e-8 for k in ('bern','tail','KL')),'invalid KL')
            require(a['top_margin']>=-EPS if a['agrees'] else a['top_margin']<=EPS,'teacher top margin')
    require(max(err)<1e-8,'lexical KL identity')
    result={k:paired([y['GL'][k]for y in words],[y['GG'][k]for y in words])for k in ('KL','bern','tail','p','top_margin')}
    result.update(n=len(words),identity_max=max(err),agree_GL=sum(x['GL']['agrees']for x in words),
                  agree_GG=sum(x['GG']['agrees']for x in words),
                  whole_GL=sum(r['whole_l_bf']for r in records),whole_GG=sum(r['whole_g_bf']for r in records),
                  KL_up_bern_down=sum(x['GG']['KL']>x['GL']['KL']+EPS and x['GG']['bern']<x['GL']['bern']-EPS for x in words),
                  KL_up_top_margin_up=sum(x['GG']['KL']>x['GL']['KL']+EPS and x['GG']['top_margin']>x['GL']['top_margin']+EPS for x in words))
    return result

def geometry(records,background):
    data=[r['geom'] if background=='actual' else r['V'][background]['geometry']for r in records]
    for g in data:
        require(tuple(v['l']for v in g)==LAY and tuple(v['o']for v in g)==OWN,'reader mapping')
    require(max(v['half_mass_error'] for g in data for v in g)<1e-9,'matched mass control')
    def matrix(arm,k):
        return np.array([[v['views'][arm][k] for v in g]for g in data])
    out={'half_mass_error_max':max(v['half_mass_error'] for g in data for v in g)}
    if background=='original':
        # The reference BF V and actual V must coincide at these four global sources.
        err=max(np.max(abs(matrix(a,'RV')-matrix(a,'R'))) for a in ('LL','LG','GL','GG'))
        require(err<1e-9,'V identity')
        out['R_RV_max']=float(err)
    decisions={}
    for weighting,weights in [('owner',[1,1,1,.25,.25,.25,.25]),('reader',[1]*7)]:
        def agg(x):return np.average(x,axis=1,weights=weights)
        by={}
        for ta,tb in [('LL','LG'),('GL','GG')]:
            metrics={}
            for k in data[0][0]['views'][ta]:
                x,y=matrix(ta,k),matrix(tb,k)
                metrics[k]=paired(agg(x),agg(y))
                if k in ('joint','post','post_cast','pre_cast','RV','R','postRV'):
                    metrics[k]['layer_delta_mean']=(y-x).mean(0).tolist()
            for k in ('alpha','position','slope'):
                x,y=(agg(np.array([[v['inputs'][j][k]for v in g]for g in data]))for j in ['L','G'])
                metrics[k]=paired(x,y)
            for pre,post in [('joint','post'),('RV','postRV')]+([('pre_cast','post_cast')] if ta=='GL' else []):
                x=matrix(tb,pre)-matrix(ta,pre)
                y=matrix(tb,post)-matrix(ta,post)
                metrics[pre+'_to_'+post]=dict(sites=int((np.sign(x)*np.sign(y)<0).sum()),
                    pages=int((np.sign(agg(x))*np.sign(agg(y))<0).sum()),total=int(x.size),
                    pages_towards_GG=int(((agg(x)>EPS)&(agg(y)<-EPS)).sum()),
                    pages_towards_GL=int(((agg(x)<-EPS)&(agg(y)>EPS)).sum()))
            # Radial & direction controls are counterfactuals, not additive losses.
            for arm in [ta,tb]:
                metrics[arm+'_norm_control']={k:stat(agg(matrix(arm,k)))for k in ('radial','post_radial','direction','post_direction')}
            by[ta+'_'+tb]=metrics
        for key in ['R','RV','joint','post','postRV']:
            g1=agg(matrix('LG',key)-matrix('LL',key))
            g2=agg(matrix('GG',key)-matrix('GL',key))
            by['mass_delta_'+key]=dict(interaction=stat(g2-g1),flipped_pages=int(((np.sign(g1)*np.sign(g2))<0).sum()))
        out[weighting]=by
        decisions[weighting]={k:agg(matrix('GG',k)-matrix('GL',k)) for k in ('R','RV','joint','post','pre_cast','post_cast')}
    return out,decisions

def v_report(records):
    def endpoint(r,bg,code):
        return r['first']['arms'][code] if bg=='actual' else r['V'][bg]['GG'if code=='111'else 'GL']
    def kl(r,bg,code):
        if bg=='actual':return r['word']['GL'if code=='000'else 'GG']['KL']
        return r['V'][bg]['KL'][int(code=='111')]
    result={}
    for bg in ['actual','unit','original']:
        def ep(r,c):return endpoint(r,bg,c)
        def contrast(v,field):return ep(v,'111')[field]-ep(v,'000')[field]
        changed=[r for r in records if not r['first']['same']]
        mm={k:paired([ep(r,'000')[k]for r in subset],[ep(r,'111')[k]for r in subset])
            for k,subset in [('margin',records),('fork_margin',changed)]}
        mm.update(teacher_KL=paired([kl(r,bg,'000')for r in records],[kl(r,bg,'111')for r in records]),
                  actual_first_distinct=len(changed),
                  background_distinct=sum(not(r['first']['same'] if bg=='actual' else r['V'][bg]['same'])for r in records),
                  actual_word_pair_winners={c:dict(Counter(ep(r,c)['winner'] for r in changed))for c in ('000','111')},
                  pair_ties={c:sum(ep(r,c)['gap']<=EPS for r in changed)for c in ('000','111')},
                  positive_net_fork_pair=sum(contrast(r,'fork_margin')>EPS for r in changed))
        result[bg]=mm
    for bg in ('unit','original'):
        result[bg+'_vs_actual']={}
        for k,ids in [('margin',records),('fork_margin',changed)]:
            def d(r,v):return endpoint(r,v,'111')[k]-endpoint(r,v,'000')[k]
            result[bg+'_vs_actual'][k]=stat([d(r,bg)-d(r,'actual')for r in ids])
    return result

def score_report(rows,scores):
    js=list(rows)
    out={};scores2={}
    if not scores:return out
    for arm in ['GL','GG','BF','GLtoGG','GGtoGL']:
        base={'GLtoGG':'GL','GGtoGL':'GG'}.get(arm,arm)
        scores2[arm]=np.array([scores[j].get(arm,scores[j][base])for j in js])
    if len(js)==48:
        roots=np.random.default_rng(6123012).integers(0,24,(50000,48),dtype=np.int64)
        roots[:,24:]+=24
    for a,b in [('GL','GG'),('GL','GLtoGG'),('GG','GGtoGL')]:
        col=paired(scores2[a],scores2[b])
        d=scores2[b]-scores2[a]
        col['corrected']=int(np.sum((scores2[a]<100-EPS)&(scores2[b]>=100-EPS)))
        col['damaged']=int(np.sum((scores2[b]<100-EPS)&(scores2[a]>=100-EPS)))
        if len(js)==48:
            col['percentile95']=np.percentile(d[roots].mean(1),[2.5,97.5]).tolist()
        out[b+'_vs_'+a]=col
    return out

def force_report(rows,scores):
    ids=[j for j in rows if rows[j]['fork'] is not None]
    out=dict(n=len(ids),no_split=len(rows)-len(ids))
    if not ids:return out
    for arm,orig,other in [('GLtoGG','GL','GG'),('GGtoGL','GG','GL')]:
        info=[rows[j]['force'][arm] for j in ids]
        m=dict(exact_other=sum(w['exact_other'] for w in info),same_after=sum(w['same_after']for w in info),
               both=sum(w['exact_other'] and w['same_after']for w in info),terminal_at_forced_token=sum(rows[j]['force'][arm]['steps']==rows[j]['fork']+1 for j in ids))
        if scores:
            m['conditional']=paired([scores[j][orig] for j in ids],[scores[j][arm]for j in ids])
            m['other_score_match']=sum(abs(scores[j][arm]-scores[j][other])<EPS for j in ids)
            m['full_recovery_among_contrasts']=sum(abs(scores[j][orig]-scores[j][other])>EPS and abs(scores[j][arm]-scores[j][other])<EPS for j in ids)
        out[arm]=m
    out['both_exact']=sum(all(a['exact_other']for a in rows[j]['force'].values())for j in ids)
    out['neither_exact']=sum(not any(a['exact_other']for a in rows[j]['force'].values())for j in ids)
    if scores:
        out['differing_scores']=sum(abs(scores[j]['GL']-scores[j]['GG'])>EPS for j in ids)
    return out

def descriptive(rows,scores):
    chosen=[j for j in rows if rows[j]['fork']is not None]
    before=[j for j in rows if rows[j]['fork']==0]
    late=[j for j in chosen if j not in before]
    samples=[r['first']for r in rows.values()]+[rows[j]['split']for j in late]
    out=dict(pages=len(rows),first_diff=len(before),late_diff=len(late),any_diff=len(chosen),
             fork_histogram=dict(sorted(Counter(str(r['fork'])for r in rows.values()).items())),
             groups={'first_all':analyze_grids([r['first'] for r in rows.values()]),
                     'split_all':analyze_grids([rows[j]['split']for j in chosen]),
                     'split_at_first':analyze_grids([rows[j]['split']for j in before]),
                     'split_later':analyze_grids([rows[j]['split']for j in late])},
             negative=dict(unique_points=len(samples),checks=2*len(samples),
               changed_min=min(a[0]for g in samples for a in g['controls']),
               max_logit_change=max(a[1]for g in samples for a in g['controls'])),
             word=word_report(list(rows.values())),V=v_report(list(rows.values())),
             generation=score_report(rows,scores),force=force_report(rows,scores),
             examples={},geometry={})
    if scores:
        for name,cond in [('better',lambda s:s['GG']>s['GL']+EPS),('worse',lambda s:s['GG']<s['GL']-EPS),('tie',lambda s:abs(s['GG']-s['GL'])<=EPS)]:
            part={j:v for j,v in rows.items() if cond(scores[j])}
            out[name]=dict(n=len(part),word=word_report(list(part.values())),
                split=analyze_grids([v['split']for v in part.values()if v['fork'] is not None]),
                force=force_report(part,scores))
        six=[j for j,r in rows.items() if scores[j]['GG']>scores[j]['GL'] and r['word']['GG']['KL']>r['word']['GL']['KL']+EPS]
        if len(rows)==48:require(six==[13,19,23,29,39,47],'six examples drift')
        out['six']=word_report([rows[j]for j in six])
    for bg in ('actual','unit','original'):
        out['geometry'][bg],gdiff=geometry(list(rows.values()),bg)
        if scores:
            d=np.asarray([scores[j]['GG']-scores[j]['GL']for j in rows])
            for key,t in gdiff.items():
                out['geometry'][bg][key]['matched_against_actual_first']=dict(
                    n_better=int((d>EPS).sum()),n_worse=int((d<-EPS).sum()),
                    **{m:dict(better_but_error_up=int(((d>EPS)&(v>EPS)).sum()),
                             worse_but_error_down=int(((d<-EPS)&(v<-EPS)).sum())) for m,v in t.items()})
    for j,r in rows.items():
        if r['fork'] is None:continue
        grid=r['split']
        out['examples'][str(j)]=dict(fork=int(r['fork']),winner={k:v['winner'] for k,v in grid['arms'].items()},
               ties=[k for k,v in grid['arms'].items() if v['gap']<=EPS],
               group_GL_top2=contrasts(grid,'margin'),group_fork=contrasts(grid,'fork_margin'),
               word=r['word'],force=r['force'],scores=scores.get(j))
    return out
def report(d):
    def num(x):return f'{x:.6f}'
    def gain(x):
        lo,hi=x['percentile95']
        return f"{x['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    gen=d['generation'];n=d['any_diff'];f=d['force'];w=d['word']
    gg=gen['GG_vs_GL'];ctrl=d['negative']
    lines=['# E4B 旧开发材料的首问路径干预','',
        f"**同一份 K1/V2 文件，GG 相对 GL 的首问平均分变化为 {gain(gg)}。** {d['pages']} 页中 {n} 页生成出现分叉，其中 {d['first_diff']} 页首词已分叉，另有 {d['late_diff']} 页在后续步骤才分叉。以下均为旧材料上的机制诊断，不是新文档验证。",
        '', 'GL 和 GG 共用 G 视觉总量规则和同一份 V，分别用默认与校准图内分配。A 开关改变当前预测位置之前的文本早层，B 改变当前预测位置早层，C 改变当前预测位置晚层。早层为 5、11、17，晚层为 23、29、35、41。每格重算同一文本前缀。早晚分界同时改变了访问深度与共享结构，不能单独归因给共享。',
        '', '## 真实首选与连续间隔','',
        f"前文晚层对照在 {ctrl['unique_points']} 个不同输入上各测两个端点。{ctrl['checks']} 次对照每次至少改变 {ctrl['changed_min']} 个前文注意力输出元素，当前全词表最大绝对变化 {ctrl['max_logit_change']:.3g}。首词本身就是分叉时不重复计数。",
        '', '在 GL 与 GG 真实第一次生成不同词元的位置，单开一个开关得到 GG 首选记为“单开成立”，在 111 上关闭这个开关丢掉 GG 首选记为“关闭失去”。二者均只针对指定背景、这一次选词。','',
        '| 开关 | 分叉页数 | 单开成立 | 关闭失去 | 两者均成立 | 排除相关并列后仍两者成立 / 可判 |',
        '|---|---:|---:|---:|---:|---:|']
    main=d['groups']['split_all']
    for k,v in main['tests'].items():
        lines.append(f"| {k} | {n} | {v['sufficient']} | {v['necessary']} | {v['both']} | {v['both_no_tie']}/{v['no_tie_n']} |")
    lines.extend(['',f"有 {main['any_other_switched']} 个分叉页至少一格由第三词胜出，{main['any_tie_switched']} 页至少一格并列第一。{main['any_other_with_positive_G_minus_L']} 页出现 GG 词虽领先 GL 词、却输给第三词。主计数按实际 argmax；无并列分母只排除相应比较涉及的四格。",
      '', '首表的连续指标固定为 GL 基准前两名之差，正值偏向 GL 基准首选。第二行使用事后已知 GG 词减 GL 词，只作解释。交互为两次边际效应之差，单位为 logit，括号内列平均绝对值。二者分母和方向不同。','',
      '| 词对和位置 | 样本 | 111−000 | 单开 A | 单开 B | 单开 C | A×C，B 关 | A×C，B 开 | 三阶交互 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name,key,field in [('首词，全体 GL 前两名','first_all','margin'),('首叉，GG 词减 GL 词','split_all','fork_margin')]:
        vals=d['groups'][key][field]
        def cell(k):
            v=vals[k]
            return f"{v['mean']:+.3f} ({v['absmean']:.3f})"
        lines.append(f"| {name} | {vals['total']['n']} | "+' | '.join(cell(k)for k in ('total','A','B','C','AC_B0','AC_B1','ABC'))+' |')
    lines.extend(['','## 强制一次选词的作用','',
         '只交换两条真实路径的第一枚不同词元，此后仍在本臂继续自由生成。主均值使用全部 48 页，无分叉页原样保留，差记零。区间按两批分别在 24 份文档内重抽，50,000 次普通配对百分位，仅描述旧材料。','',
         '| 原读法 → 强制词来源 | 整答词元序列完全等于对手 | 分叉页平均分变化 | 48 页平均分变化与 95% 区间 | 改到满分 / 从满分跌落 |',
         '|---|---:|---:|---:|---:|'])
    for k,original in [('GLtoGG','GL'),('GGtoGL','GG')]:
        change=gen[k+'_vs_'+original]
        lines.append(f"| {original} → {k[-2:]} | {f[k]['exact_other']}/{n} | {f[k]['conditional']['mean']:+.2f} | {gain(change)} | {change['corrected']}/{change['damaged']} |")
    lines.extend(['',f"双向交换都完全复现对方序列 {f['both_exact']}/{n}，两个方向都未复现 {f['neither_exact']}/{n}。前者说明在对应前缀和剩余读法下，交换这一个词元已足以改变整答。序列复现不保证答对，强制动作也不可直接部署。",
        '', '## 首问首词的 KL 分解','',
        '把教师首选词与其他词分成两组。总 KL 等于该首选词的二项 KL，加上按教师其他词质量加权的条件 KL。其他词含竞争者，不能当作纯噪声。','',
        '| 子集 | 页数 | GG−GL 总 KL | 二项部分 | 其余条件部分 | 整答与教师一致 GL → GG |',
        '|---|---:|---:|---:|---:|---:|'])
    for name,word in [('全部页',w),('首问升分',d['better']['word']),('首问降分',d['worse']['word']),('事后六例',d['six'])]:
        lines.append(f"| {name} | {word['n']} | {num(word['KL']['mean'])} | {num(word['bern']['mean'])} | {num(word['tail']['mean'])} | {word['whole_GL']} → {word['whole_GG']} |")
    lines.extend(['',f"第 39 页的实际二项 KL 差为 {witness(d,39,'bern'):+.4f}，其他词条件项差为 {witness(d,39,'tail'):+.4f}。该页 GG 相对 GL 的总 KL 增幅为 {witness(d,39,'KL'):+.4f}。首问全体分解的最大绝对误差为 {w['identity_max']:.3g}。六例按首问得分与同一步 KL 均升高筛选，只适合解释。",
        '', '## 局部几何与 V 背景','',
        '在每种 V 背景内沿 GL 轨迹取相同输入重算两种读出。下表是首问最后输入位置的 GL→GG 损失差，正数表示 GG 更差。先在各物理源内平均读取层，再按四个物理源等权。末两列为两臂各自重算全部前缀后 GG 减 GL 的首词 KL 与 GL 基准固定词对差变化。不同背景的上游查询也可能变化。','',
        '| 视觉 V | 同 V 固定总量 | 原 V 固定总量 | 原 V 与原总量 | 归一化后 | 载体舍入再归一化 | 首词 KL 差 | 固定词对变化 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for bg,name in [('actual','实际校准 V2'),('unit','单位倍率 V2'),('original','全局源原 V')]:
        obj=d['geometry'][bg]['owner']['GL_GG']
        val=[obj[k]['mean']for k in ('R','RV','joint','post','post_cast')]+[d['V'][bg][k]['mean']for k in ('teacher_KL','margin')]
        lines.append('| '+name+' | '+' | '.join(f'{x:+.5f}' for x in val)+' |')
    geom=d['geometry']['actual']['owner']['GL_GG'];rr=d['geometry']['actual']['reader']['GL_GG']
    lines.extend(['', f"实际 V 背景下，按四源等权，归一化前后误差差值变号 {geom['joint_to_post']['pages']}/48 页，按七个读取层等权变号 {rr['joint_to_post']['pages']}/48 页。按读层等权的投影后和归一化后差分别为 {rr['joint']['mean']:+.5f} 和 {rr['post']['mean']:+.5f}。两处绝对误差的尺度不同，解释排序须保持各自参考。",
      '',f"保原始参考方向只换模长时，GL、GG 的归一化后误差分别为 {geom['GL_norm_control']['post_radial']['mean']:.3g}、{geom['GG_norm_control']['post_radial']['mean']:.3g}。保模长换方向时分别为 {geom['GL_norm_control']['post_direction']['mean']:.5f}、{geom['GG_norm_control']['post_direction']['mean']:.5f}。径向与方向对照不可直接相加。归一化后采用真实 RMSNorm 计算的载体舍入列是局部重评，不能单独证明下游任务效应。",
      '', '数值明细见 [pathstats.json](public/pathstats.json)。执行 python -B pathstats15.py 将从指定 48 份匿名记录和首问分数复算，已存在的输出必须逐字节一致。'])
    return '\n'.join(lines)+'\n'

def witness(d,j,k):
    w=d['examples'][str(j)]['word']
    return w['GG'][k]-w['GL'][k]

def main(smoke=False):
    ids=[13,39,2] if smoke else list(range(48))
    rows=read_records(ids)
    scores={} if smoke else read_scores(rows)
    obj=descriptive(rows,scores)
    finite(obj)
    if smoke:
        print(json.dumps(dict(controls=obj['negative'],tests=obj['groups']['split_all']['tests'])))
        return
    obj['schema']='R15-E4B-path-v1'
    obj['scope']='retrospective old DEV48; first answer only'
    obj['input']={'code':rows[0]['code'],'sha':{f'{j:02d}':digest(PUB/'path1'/f'{j:02d}.json')for j in rows},
                  'scores':digest(PUB/'path_scores.csv')}
    doc=report(obj)
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1)+'\n'
    atomic(PUB/'pathstats.json',raw)
    atomic(ROOT/'pathstats.zh.md',doc)
    print('PASS',obj['pages'],obj['any_diff'],obj['negative'],obj['force']['both_exact'])
if __name__=='__main__':main('--smoke' in sys.argv[1:])
