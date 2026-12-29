"""R11 §7 descriptive and same-price checks. Invoked after every prediction lock and scoring.
No model, labels or layout selection logic. The only external input this module can read is
the R10 legacy diagnostic summary 'observed.json' in the R11 run directory.
"""
from __future__ import annotations
import itertools,json,math,collections,hashlib
from pathlib import Path
import numpy as np
import stat11 as s

EPS=s.EPS


def _fmt(x):
    return '—'if x is None else f'{x:.3f}'


def _brief(values,ids):
    a=s._vector(values,48);mu=float(np.mean(a));absolute=abs(a)
    ix=int(np.argmax(absolute));t=int(np.argmax(a));w=int(np.argmin(a))
    boot=a[s._draws()].mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    lo12,hi12=np.quantile(boot,[.025/12,1.-.025/12])
    loo=(a.sum()-a)/47
    return dict(mean=mu,low=float(lo),high=float(hi),low12=float(lo12),high12=float(hi12),
            equiv_descriptive=bool(-2<lo and hi<2),equiv_conservative=bool(-2<lo12 and hi12<2),
            dev2=float(a[:24].mean()),dev1=float(a[24:].mean()),
            peak_abs_parent=ids[ix],peak_abs_value=float(a[ix]),best_parent=ids[t],best=float(a[t]),
            worst_parent=ids[w],worst=float(a[w]),min_omit=float(loo.min()),max_omit=float(loo.max()),
            **s._signed(a))


def _check_legacy(observed,ids):
    data=observed['absolute_gap'];seen=observed['seen']
    rows=[];pairs=[];parents=[];ctr=collections.Counter()
    for rate,expected in [(1.25,[15,33]),(1.5,[13,35])]:
        for changed,n in zip((True,False),expected):
            pos={1.25:'1.25',1.5:'1.50'}[rate]
            k=next(k for k in [pos+'_'+str(changed),str(rate)+'_'+str(changed)]if k in data)
            old=data[k]
            sel=[a for a in seen if a['tag']in 'BENM' and a['rate']==rate and bool(a['changed'])==changed]
            s.require(len(sel)==old['n']==n,('old action count',k))
            counts=collections.Counter(t['anchor']for t in sel)
            s.require(counts==old['anchors'],('old anchors',k))
            x,y=[np.stack([s._vector(u[rule+'_d'],48)for u in sel])for rule in ('LS','IP')]
            first,after=abs(x).mean(0),abs(y).mean(0)
            one=dict(rate=rate,K1_changed=changed,n_pairs=n,n_parents=48,n_anchors=len(counts),
                   repeating_anchors=sum(v>1 for v in counts.values()),largest_repetition=max(counts.values()),
                   anchors=dict(counts),LS_abs=float(first.mean()),IP_abs=float(after.mean()),
                   LS_absmean=float(abs(x.mean(1)).mean()),IP_absmean=float(abs(y.mean(1)).mean()),
                   **_brief(first-after,ids))
            for key in ('LS_abs','IP_abs','LS_absmean','IP_absmean'):
                s.require(abs(one[key]-old[key])<1.e-8,('old absolute gap',k,key))
            s.require(abs(one['mean']-old['diff'])<1.e-8,('old delta',k))
            if 'ordinary'in old:s.require(np.allclose([one['low'],one['high']],old['ordinary'],rtol=0,atol=1.e-8),
                                       ('old bootstrap',k,one['low'],one['high'],old['ordinary']))
            rows.append(one)
            for i,r in enumerate(sel):
                s.require((r['K1a']!=r['K1b'])==changed,'K1 classification mismatch')
                ctr[rate,r['tag']]+=1
                pairs.append(dict(model=r['tag'],rate=rate,j=r['pair'],pair_id=r['id'],
                        K1_changed=changed,K1_before=r['K1a'],K1_after=r['K1b'],K1_delta=r['K1b']-r['K1a'],
                        anchor=r['anchor'],anchor_count=counts[r['anchor']],neighbor=r['neighbor'],
                        moves=r['moves'],donors=r['donors'],LS_d=float(x[i].mean()),IP_d=float(y[i].mean()),
                        LS_abs=float(abs(x[i]).mean()),IP_abs=float(abs(y[i]).mean()),
                        LS_absmean=float(abs(x[i].mean())),IP_absmean=float(abs(y[i].mean()))))
            for j,parent in enumerate(ids):
                parents.append(dict(rate=rate,K1_changed=changed,j=j,parent=parent,LS=float(first[j]),
                        IP=float(after[j]),reduction=float(first[j]-after[j])))
    s.require(len(ctr)==8 and set(ctr.values())=={12},'legacy population')
    return rows,pairs,parents


def _cells(layout,glob,width):
    s.require(len(layout)==len(width)and all(len(r)==2 and all(int(k)==k and 1<=k<=5 for k in r)for r in layout),
              'Invalid integer layout')
    pair=collections.Counter(tuple(int(v)for v in row)for row in layout)
    exposure=sum(layout[g][0]==1 for g in glob)
    count=sum(width[g]for g in glob if layout[g][0]==1)
    K=collections.Counter(int(r[0])for r in layout)
    V=collections.Counter(int(r[1])for r in layout)
    S=sum(4.**(-layout[g][0])for g in glob)
    Sw=sum(width[g]*4.**(-layout[g][0])for g in glob)
    cap=sum(sum(r)*w for w,r in zip(width,layout))
    return dict(pairs=dict(sorted(('/'.join(map(str,k)),int(v))for k,v in pair.items())),
               K1_sources=int(exposure),K1_units=int(count),K_hist=dict(K),V_hist=dict(V),S=float(S),Sw=float(Sw),
               cap=int(cap),rate=float(cap/(2.*sum(width))))


def _canonical(z):
    return hashlib.sha256(json.dumps(z,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def _rotations(u,unit):
    """Require exact full-pair rotation within width strata and all matched bytes."""
    layouts=u['layouts'];width=u['width'];glob=sorted(u['glob'])
    s.require(all(int(w)==w and w>0 for w in width),'positive integral relative prices required')
    s.require(len(set(glob))==len(glob)and min(glob)>=0 and max(glob)<len(width),'invalid global subset')
    names=sorted([k for k in layouts if k.startswith('Jrot')])
    ref=layouts['J'];orig=_cells(ref,glob,width)
    s.require(orig['cap']==3*sum(width),'J price')
    levels=[[s for s in glob if width[s]==w]for w in sorted(set(width[s]for s in glob))]
    size=math.lcm(*map(len,levels));used={_canonical(ref):0};repeat=[];expected={}
    for step in range(1,size):
        v=[list(x)for x in ref]
        for layer in levels:
            for j,origin in enumerate(layer):
                v[layer[(j+step)%len(layer)]]=list(ref[origin])
        h=_canonical(v)
        if h in used:repeat.append(dict(step=step,already=used[h]));continue
        used[h]=step;expected[h]=v
    s.require(set(_canonical(layouts[k])for k in names)==set(expected)and len(names)==len(expected),
              ('missing nonidentical rotations or duplicated J',unit,names))
    prices=[]
    def cost(name):
        y=s._vector(u['bytes'][name],48,'physical sizes')
        s.require((y>0).all()and (np.rint(y)==y).all(),'invalid paid amount')
        return y
    fees=cost('J')
    for name in ['J',*names,'12','21']:
        current=layouts[name]
        pre=_cells(current,glob,width)
        s.require(pre['cap']==orig['cap']and np.array_equal(cost(name),fees),
                  ('J QKs are not equal price',unit,name))
        if name not in ('12','21'):
            s.require(pre==orig,('noninvariant J histogram',unit,name))
            s.require(all(a==b for i,(a,b)in enumerate(zip(current,ref))if i not in glob),
                    ('non-global pair altered',unit,name))
        prices.append(dict(unit=unit,layout=name,capacity=pre['cap'],sha=_canonical(current),**pre,
                    min_bytes=int(fees.min()),max_bytes=int(fees.max()),mean_bytes=float(fees.mean()),
                    right_shift_equivalent=used.get(_canonical(current)),globals=glob,width_groups=levels,
                    duplicate_shifts=repeat,KV_pairs=[current[g]for g in glob]))
    return names,prices


def _certify_panels(unit,u):
    g=u['groups'];layout=u['layouts'];w=u['width'];glob=u['glob']
    groups=[list(v)if isinstance(v,(list,tuple))else [int(v)]for v in g]
    charges={sum(w[s]for s in lst)for lst in groups};s.require(len(charges)==1,'group widths')
    offset=next(iter(charges));W=sum(w);receipt=[]
    for panel in s.PANELS:
        hkey=panel+'_H';h=layout[hkey];b=3*W if panel=='A150'else 4*W-offset
        high=s._vector(u['bytes'][hkey],48)
        s.require(_cells(h,glob,w)['cap']==b+offset,('reference price',unit,panel))
        if panel=='A150':
            s.require(all(h[k][0]==2 for k in glob),'bad reference K')
        else:s.require(all(tuple(t)==(2,2)for t in h),'bad 2/2 reference')
        ref={};fees=None
        for i,layer in enumerate(groups):
            for turn in (['K','V']if panel=='A22'else ['K']):
                name=panel+'_'+turn+str(i);v=layout[name]
                check=[list(p)for p in h]
                for q in layer:check[q][int(turn=='V')]=1
                s.require(v==check,('bad group action',unit,panel,name))
                count=_cells(v,glob,w)
                s.require(count['cap']==b,('unmatched nominal group price',unit,panel,name))
                unpaired={k:v for k,v in count.items()if k!='pairs'}
                prev=ref.setdefault(turn,unpaired);s.require(prev==unpaired,(unit,panel,name,'K or V histogram differs'))
                y=s._vector(u['bytes'][name],48,'file bytes')
                s.require((y>0).all()and (y<high).all()and (np.rint(y)==y).all()and (np.rint(high)==high).all(),
                       (unit,panel,name,'expected a real and strictly lower fee'))
                if fees is None:fees=y
                s.require(np.array_equal(y,fees),(unit,panel,name,'paid bytes differ'))
                receipt.append(dict(unit=unit,panel=panel,layout=name,group=i,sha=_canonical(v),
                    high_sha=_canonical(h),min_high_bytes=int(high.min()),max_high_bytes=int(high.max()),
                    high_mean=float(high.mean()),min_bytes=int(y.min()),max_bytes=int(y.max()),
                    low_mean=float(y.mean()),difference=float((high-y).mean()),**count))
    return receipt

def _read_metrics(raw,rawunit,field):
    data=raw.get(field,{})
    if not data:return {}
    require_keys=['first','second','kl']
    out={}
    for metric,table in data.items():
        rows={}
        if not isinstance(table,dict):raise ValueError(('wrong metrics interface',metric))
        for layout,entries in table.items():
            if not isinstance(entries,dict):raise ValueError(('wrong metrics interface',metric,layout))
            for name,nums in entries.items():
                if nums is None:continue
                n=np.asarray(nums,float)
                if n.shape==(48,2)and metric=='kl':n=n.mean(1)
                s.require(n.shape==(48,)and not np.isinf(n).any(),('unexpected metric',metric,name,n.shape))
                rows[layout,name]=n
        out[metric]=rows
    for key in require_keys:s.require(key in out,('no matched auxiliary metric',field,key))
    return out


def _arm(r,layout,name):
    a=s._pick(r,layout,name)
    s.require(a is not None,(layout,name,'complete paired outcomes required'))
    return a


def _first_levels(meta,arms,metrics,layout,rule,out):
    key=(layout,rule)
    y=_arm(arms,layout,rule)
    records={k:v[key]for k,v in metrics.items()if key in v}
    for k,z in records.items():
        s.require(np.isfinite(z).all(),('nonfinite metric',layout,rule,k))
    if metrics:
        for k in ('first','second','kl'):s.require(k in records,('missing metric',layout,rule,k))
        s.require(np.allclose(y,np.minimum(records['first'],records['second']),atol=1.e-8,rtol=0),
                   ('ANLS mismatch',layout,rule))
    for sample,sl in s.SLICES.items():
        v=y[sl]
        out.append(dict(**meta,layout=layout,rule=rule,sample=sample,n=len(v),mean_U=float(v.mean()),
                   floor_count=int((v<=5).sum()),ceiling_count=int((v>=95).sum()),floor_limited=bool(v.mean()<=5),
                   ceiling_limited=bool(v.mean()>=95),**{k:float(z[sl].mean())for k,z in records.items()}))


def _shift_tests(unit,u,metrics,ids,names):
    scores=u['U'];levels=[];comparisons=[];perpage=[]
    base=['J',*names,'12','21']
    for name in base:
        for rule in ['0','IP']:
            _first_levels(dict(unit=unit,panel='rotations'),scores,metrics,name,rule,levels)
    if not names:return levels,comparisons,perpage
    for rule in ['0','IP']:
        j=_arm(scores,'J',rule)
        v=np.stack([_arm(scores,x,rule)for x in names])
        main=dict(against_equal_mean=j-v.mean(0),against_best_page_diagnostic=j-v.max(0),
                  against_worst_page_diagnostic=j-v.min(0))
        main.update({'against_'+x:j-_arm(scores,x,rule)for x in base[1:]})
        for key,delta in main.items():
            comparisons.append(dict(unit=unit,rule=rule,comparison=key,**_brief(delta,ids)))
            perpage.append(dict(unit=unit,rule=rule,comparison=key,delta=delta.tolist()))
    return levels,comparisons,perpage


def _new_tests(name,unit,table,rawunit,panel,ids):
    if not table['available']:return [],[],[],[],[]
    x=table['source'];k=len(table['groups'])
    scores=unit['single'if x=='single'else'U']
    meta=_read_metrics(rawunit,unit,'single_metrics'if x=='single'else'metrics')
    levels=[];pairs=[];docs=[];totals=[];vectors=[]
    for z in [panel+'_H']+[panel+'_'+q+str(i)for q in ('KV'if panel=='A22'else'K')for i in range(k)]:
        for rule in ('0','C'):
            _first_levels(dict(unit=name,panel=panel),scores,meta,z,rule,levels)
    raw=np.stack([_arm(scores,panel+'_K'+str(i),'0')for i in range(k)])
    new=np.stack([_arm(scores,panel+'_K'+str(i),'C')for i in range(k)])
    Vraw=np.stack([_arm(scores,panel+'_V'+str(i),'0')for i in range(k)])if panel=='A22'else None
    Vnew=np.stack([_arm(scores,panel+'_V'+str(i),'C')for i in range(k)])if panel=='A22'else None
    if panel=='A22':s.require(np.allclose(Vraw,Vnew,atol=EPS,rtol=0),'C must be inactive when K is protected')
    cases=[('source',i,j)for i,j in itertools.combinations(range(k),2)]
    if panel=='A22':cases.extend([('K_vs_V',i,i)for i in range(k)])
    bykind={}
    for comp,i,j in cases:
        if comp=='source':a,b=raw[i]-raw[j],new[i]-new[j]
        else:a,b=Vraw[i]-raw[i],Vnew[i]-new[i]
        info=dict(unit=name,panel=panel,source=x,contrast=comp,i=i,j=j)
        bykind.setdefault(comp,[]).append((a,b))
        for act,z in [('0',a),('C',b),('reduction',abs(a)-abs(b))]:
            pairs.append(dict(**info,rule=act,abs_after_mean=float(abs(z.mean())),mean_abs=float(abs(z).mean()),
                              **_brief(z,ids)))
    for comp,parts in bykind.items():
        first,second=np.stack(parts).transpose(1,0,2)
        a,b=abs(first).mean(0),abs(second).mean(0)
        info=dict(unit=name,panel=panel,source=x,contrast=comp,actions=len(parts))
        for j,p in enumerate(ids):
            docs.append(dict(**info,j=j,parent=p,batch='DEV2'if j<24 else'DEV1',
                       abs0=float(a[j]),absC=float(b[j]),reduction=float(a[j]-b[j])))
        totals.append(dict(**info,abs0=float(a.mean()),absC=float(b.mean()),
            abs_after_mean0=float(abs(first.mean(1)).mean()),abs_after_meanC=float(abs(second.mean(1)).mean()),**_brief(a-b,ids)))
        vectors.append(dict(**info,values0=a.tolist(),valuesC=b.tolist()))
    for r,arr in [('0',raw),('C',new)]:
        distinct=arr.mean(1);a=float(distinct.min());b=float(distinct.max());mid=float(np.median(distinct))
        choice_hi,choice_lo=s.extremes(distinct)
        low=new[choice_lo].mean(0)-raw[choice_lo].mean(0)
        high=new[choice_hi].mean(0)-raw[choice_hi].mean(0)
        for label,delta in [('low_group_change',low),('high_group_change',high)]:
            pairs.append(dict(unit=name,panel=panel,source=x,contrast=label,i=-1,j=-1,rule=r,
                selected_by=r,positions=(choice_lo.tolist()if label.startswith('low')else choice_hi.tolist()),
                min_group_mean=a,median_group_mean=mid,max_group_mean=b,lower_span=mid-a,upper_span=b-mid,
                **_brief(delta,ids)))
    return levels,pairs,docs,totals,vectors


def _legacy_file():
    path=s.ROOT/'observed.json'
    s.require(path.resolve(strict=True)==path and path.is_file(),'R10 summary unavailable or symbolic link')
    with path.open(encoding='utf8')as f:old=json.load(f)
    return {k:old[k]for k in ['absolute_gap','seen']}


def _table(columns,rows):
    return ['| '+' | '.join(columns)+' |','|'+'---|'*len(columns),
            *['| '+' | '.join([str(z)for z in row])+' |'for row in rows]]


def _pair_ci(r):
    return f"{r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]"


def _markdown(old,new,perms,pairs):
    tab=['# 布局敏感性复核','',
      '本附表为 R11 第 7 节的描述性对照。所有差值先在同一父文档内形成，动作对等权，再在文档间等权。区间是 50,000 次配对重抽的普通 95% 百分位。正的收缩值表示逐文档绝对差较小。所有动作对均保留。首问、次问、KL 和原始命中率见 levels.csv。','',
      '## 旧动作的绝对分差','',
      '旧 B3 动作由重复锚点构成，按 K1 源数量是否改变作事后分层。每组动作数不作为统计样本数，父文档仍为 48。邻居减锚点的移动、供款来源和锚点重复次数见 historical_pairs.csv。','']
    tab+=_table(['净位','K1 数改变','动作对','锚点数','LS 逐页绝对差','IP 逐页绝对差','平均后取绝对值 LS/IP','收缩及区间'],
        [[row['rate'],'是'if row['K1_changed']else'否',row['n_pairs'],row['n_anchors'],_fmt(row['LS_abs']),
         _fmt(row['IP_abs']),_fmt(row['LS_absmean'])+'/'+_fmt(row['IP_absmean']),_pair_ci(row)]for row in old])
    tab+=['','## 新面板','',
      'A150 比较各 K 降位布局，A22 同时比较 K 降位的来源和同位置降 K 或降 V。V 降位时 C 无动作。仅当同一比较的区间整个落在预设范围内，才对那个差值作近似等效描述。逐页绝对差缩小本身不代表等效。','']
    tab+=_table(['面板','单元','差值','口径','动作对','0 逐页绝对差','C 逐页绝对差','平均后取绝对值 0/C','收缩及区间'],
        [[row['panel'],row['unit'],row['contrast'],row['source'],row['actions'],_fmt(row['abs0']),_fmt(row['absC']),
         _fmt(row['abs_after_mean0'])+'/'+_fmt(row['abs_after_meanC']),_pair_ci(row)]for row in new])
    tab+=['','## 位置与高低端','',
      '下表按原读法下各静态布局在 48 页的均值找最差/最好组，并列等权。位宽未动时列出这些组切换到 C 后的变化。其余比较及每组中位数见 placement_pairs.csv。最差、最佳按原始均值排序，属于事后解释，不是额外部署规则。','']
    tab+=_table(['面板','单元','原始低/中/高','排序组','C 减原始及区间','胜/负/平','最差页差'],
          [[r['panel'],r['unit'],'/'.join(_fmt(r[i])for i in ('min_group_mean','median_group_mean','max_group_mean')),
           '低'if r['contrast'].startswith('low')else'高',_pair_ci(r),f"{r['wins']}/{r['losses']}/{r['ties']}",_fmt(r['worst'])]
              for r in pairs if r['rule']=='0' and r['contrast'].endswith('group_change')])
    tab+=['','## 等费循环移位','',
        '对原 J 的全局来源，按相同收费宽度循环移动整对 K/V。位置集合内的直方图、K1 数、每页实付及重复检查见 rotations.csv。下表列出 J 相对所有非同一循环移位等权均值与统一配置之差。若仅相对统一配置好，不能据此认定选择了正确位置。','']
    tab+=_table(['模型','读法','比较','J 减对照及区间','胜/负/平','最差页差'],
       [[r['unit'],r['rule'],r['comparison'],_pair_ci(r),f"{r['wins']}/{r['losses']}/{r['ties']}",_fmt(r['worst'])]
       for r in perms if r['comparison']in ('against_equal_mean','against_12','against_21')])
    tab+=['','若最强臂退化或者两边都集中在 0 或满分，仅报告差距缩小。不可据这些已测动作断言整个搜索空间对布局不敏感，亦不可把移位的结果完全归为读者数量。','']
    return '\n'.join(tab)


def run(data,out=None,stats=None,*,legacy=True):
    """Emit §7 independently of the locked decision. Metrics have shape metrics[name][layout][rule][48]."""
    ids,units=s._read_units(data)
    if stats is None:stats=s.run(data,descriptive_ci=False)
    s.require(stats['parents']==ids and s._text(data) and
              stats['input_sha']==hashlib.sha256(s._text(data).encode()).hexdigest(),'mismatched main scoring inputs')
    old,oldpairs,olddocs=_check_legacy(_legacy_file(),ids)if legacy else ([],[],[])
    cert=[];rot=[];perms=[];docrot=[];levels=[];pairs=[];docs=[];totals=[];vectors=[]
    incomplete=[]
    for name,v in units.items():
        raw=data['units'][name]
        cert+=_certify_panels(name,raw)
        if name in s.G:
            names,pricing=_rotations(raw,name)
            rot+=pricing
            a,b,c=_shift_tests(name,v,_read_metrics(raw,v,'metrics'),ids,names)
            levels+=a;perms+=b;docrot+=c
        for panel in s.PANELS:
            p=stats['panels'][panel][name]
            if not p['available']or not p['technical']:
                incomplete.append(dict(unit=name,panel=panel,reason=p.get('reason','unresolved technical checks')))
                continue
            a,b,c,t,vec=_new_tests(name,v,p,raw,panel,ids)
            levels+=a;pairs+=b;docs+=c;totals+=t;vectors+=vec
    report=dict(legacy=old,new=totals,rotations=perms,incomplete=incomplete,
                seed=s.SEED,draws=s.DRAWS,declared_main=False,n_parents=len(ids))
    if out is not None:
        d=s._output_folder(out)
        s._save_json(d/'summary.json',report)
        s._save_json(d/'by_parent.json',dict(rotations=docrot,panel=vectors))
        for key,rows in dict(historical=old,historical_pairs=oldpairs,historical_parents=olddocs,
                        panels=totals,placement_pairs=pairs,panel_parents=docs,
                        controls=perms,rotations=rot,fees=cert,levels=levels).items():
            s._csv(d/(key+'.csv'),rows)
        text=_markdown(old,totals,perms,pairs)
        with (d/'summary.zh.md').open('x',encoding='utf8')as f:f.write(text)
    return report
