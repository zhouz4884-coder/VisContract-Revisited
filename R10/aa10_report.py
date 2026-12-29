"""Chinese A1/A2 evidence renderer. Returns text. The CLI does not load a scorer."""
import argparse
from statistics import mean
import aa10_audit as aa


def _fmt(x):
    if x is None:return '—'
    if type(x)is float:return f'{x:.6g}'
    return str(x)


def _table(head,rows):
    if not rows:return []
    parts=['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']
    parts+=['|'+'|'.join(map(_fmt,r))+'|'for r in rows]
    return parts+['']


def _n(z,key):
    return len(z['pairs'][key]['forks'])if key in z['pairs']else None


def _old_points(points):
    out=[]
    for x in points:
        t=x['audit']
        if 'old_comparisons'in t:out.extend([len(t['old_mismatch']),t['old_comparisons']])
    return f'{sum(out[1::2])-sum(out[::2])}/{sum(out[1::2])}'if out else '—'


def render(panels):
    """Pass separate verified outputs of aa10_audit.collect. Never opens data."""
    panels=list(panels)
    earliest=[]
    summary=[];numeric=[];trace=[];legacy=[];real=[];gates=[];forks=[];issues=[];mapped=[];quality=[]
    for panel in panels:
        tag=panel['tag'];kind=panel['stage']
        if panel['missing'] and kind!='Reg':issues.append(f"{kind}{tag} 缺 {len(panel['missing'])} 槽")
        for name,block in panel['groups'].items():
            points=block['pages'];budget=points[0]['audit']['rate']
            key=f'{kind}{tag} {budget}'
            seen=len(points)
            for lay,view in points[0]['audit']['physical'].items():
                arm=key+'/'+lay;status=block['checks'][lay]
                assert all(p['audit']['physical'][lay]['mapping']==view['mapping'] for p in points)
                mapping='、'.join(f'{i}→{v}'for i,v in view['mapping'].items())
                mapped.append([arm,seen,mapping,f"{view['qheads']}/{view['kvheads']}/{view['dim']}",
                        view['scale'],'无'if not view['softcap']else view['softcap']])
                maximum=status['maxima'];mat=status['logit_max'];head=status['head_absmax']
                numeric.append([arm,maximum['split_shift_max'],maximum['tolerance_ratio'],len(status['local_fail']),
                     head.get('fp64_split'),head.get('fp64_shift'),maximum['native_direct'],
                     max(mat.get('direct0__shift00',0),mat.get('direct1__shift11',0)),
                     max(mat.get('direct0__split00',0),mat.get('direct1__split11',0)),
                     f"{len(status['nohook_fail'])}/{len(status['nohook_seen'])}"])
                def forks_per_pair(a,b):
                    return '/'.join(str(_n(block,lay+'/'+a+x+'__'+b+(x if b=='native'else x+x)))for x in '01')
                summary.append([arm,forks_per_pair('solo','native'),forks_per_pair('native','split'),
                      forks_per_pair('native','shift'),forks_per_pair('direct','split'),forks_per_pair('direct','shift')])
                if lay+'/nshift'in block['checks']:
                    v=block['checks'][lay+'/nshift']
                    def counts(u,t):
                        return '/'.join(str(_n(block,lay+'/8/'+u+x+'__'+t+(x+x if t=='nshift'else x)))for x in '01')
                    real.append([arm,points[0]['numeric']['mask_dtype'],counts('native','sham'),counts('native','nshift'),
                        counts('sham','nshift'),len(v['zero_mask_fail']),v['maxima']['sham_kernel'],v['maxima']['self_offset'],
                        v['head_absmax']['ORIG_vs_applied'],v['head_absmax']['tolerance_ratio']])
                if 'graded'in block:
                    gd=block['graded']['layouts'][lay];ns=gd.get('nshift',{})
                    gates.append([arm,gd['status'],ns.get('status'),ns.get('strict_combined'),gd['native_sequences'],
                       gd['matched_sequences'],gd['local'],gd['sham']])
            if 'legacy'in block['checks']:
                tab=block['checks']['legacy']
                for point in points:
                    n=point['numeric'];fork=n['pairs']['legacy/end__joint']
                    changes=[(phase,fork[phase])for phase in ('first','own')if phase in fork]
                    if not changes:continue
                    stage,info=changes[0]
                    position=info['at'];start=n['arms']['legacy']['layers'].get(f'{stage}/{position}/end__joint',{})
                    def probe(x):return start.get(x,{}).get('maximum')
                    earliest.append([key,point['slot'],point['index'],stage,position+1,info['common'],
                        '/'.join(map(str,info['tokens'])),'/'.join(_fmt(x)for x in info['top2_margin']),
                        start.get('first_layer'),probe('attention'),probe('o_proj'),probe('layer'),start.get('q',{}).get('layer')])
                    break
                n=tab['maxima']
                val=mean(p['scored']['legacy']['comparisons']['end__joint']['U']for p in points)if panel['scored']else None
                legacy.append([key,_old_points(points),_n(block,'legacy/end__joint'),_n(block,'legacy/end__cc11'),
                       _n(block,'legacy/old__cc00'),_n(block,'legacy/old__no_op'),n['joint_native'],val])
            if 'graded'in block and block['graded']['effects']:
                for form,z in block['graded']['effects']['U'].items():
                    quality.append([key,form,z['D00'],z.get('D10'),z.get('D01'),z['D11'],z['I'],
                           z.get('H'),z.get('C_alpha'),z.get('C_m'),z.get('closer'),z.get('closer_means')])
            for p in points:
                num=p['numeric'];idx=p['index']
                if kind=='Reg':
                    z=num['arms']['legacy']['layers']
                    for stage in ('first','fixed'):
                        t=z.get(f'{stage}/0/end__joint')
                        if t:
                            def gap(which):return t.get(which,{}).get('maximum')
                            trace.append([key,idx,stage,t['first_layer'],t['first_part'],gap('attention'),gap('o_proj'),
                               gap('layer'),t.get('q',{}).get('layer'),num['arms']['legacy']['logit_max'].get('end__joint')])
            for k,v in block['pairs'].items():
                if not v['forks']:continue
                for idx in v['forks'][:1]:
                    p=next(row for row in points if row['index']==idx)
                    z=p['numeric'];diff=z['pairs'][k]
                    for stage in ('first','own','fixed'):
                        if stage not in diff:continue
                        t=diff[stage];j=t.get('at')
                        part,arm=k.rsplit('/',1)
                        case=part.removesuffix('/8')
                        if '/8'in part:case+='/nshift'
                        path=z['arms'].get(case,{}).get('layers',{}).get(f'{stage}/{j}/{arm}',{})
                        forks.append([key,k,len(v['forks']),idx,stage,j,t.get('common'),
                           '/'.join(_fmt(i)for i in t.get('top2_margin',[])),path.get('first_layer'),path.get('first_part')])
                        break
    text=['# A1 与 A2 端点检查','',
      '原始页号按旧清单。Reg 是首词定位，Old 是原私有源，Mech 是实际全局源。主体分支只使用自己当前的查询与生成历史。首词相同不能证明完整生成闭合。','']
    if not quality and not any(p['scored']for p in panels):
        text+=['此表未读取任务标签，未计算 U，未判定原生机制成立。','']
    if issues:text+=['；'.join(issues)+'。按现有记录报告数值，不能替代完整面板。','']
    if legacy:
        text+=['## 旧私有作用范围','',
         '旧输出一致率按每页每臂的首问和自主二问同时一致计。仅当主程序正式传入评分器时，最后一列才有任务分。旧版的原生加差联合移植与整体重建端点分列。','']
        text+=_table(['组','旧回归','end/joint 分叉页','end/cc11','old/cc00','旧无操作','旧局部最大差','joint−end U'],legacy)
        if earliest:
            text+=['### 旧版 end 与 joint 的首个自主分叉','',
                   '按旧运行顺序给出第一处不同的生成词，词次从 1 起算并包含真实终止符。层号从 0 起算。这里只在输入历史相同且确有该步钩子时解释层内差异。','']
            text+=_table(['组','旧槽','页号','阶段','第几词','同输入','词元 ID','前二间隔','起始层','注意力差','投影后差','层后差','查询首差层'],earliest)
    text+=['## 物理源与数值控制','',
        '映射从实际读取层指向档案物理源。逐页核对所有读者与分组，未重复计价。attention softcap 来自调用参数，不能凭它判断最终词表是否有 softcap。','']
    text+=_table(['组','页数','读层→源','查询头/KV头/维度','缩放','注意力 softcap'],mapped)
    text+=['FP32 误差按有效查询位置取最大。容差比为分量误差除以 1e−5 加 1e−4 倍参考绝对值。FP64 仅覆盖详细定位页的末个有效预测查询。末两种 logits 差限制在相同提示、前一回答词均相同的步骤。','']
    text+=_table(['组','两公式差','容差比','超限页','FP64 显式差','FP64 平移差','原生与直接差',
                  'direct/shift logits','direct/split logits','关钩失败/已查'],numeric)
    text+=_table(['组','页号','历史','最早差异层','最早位置','注意力差','投影后差','层后差','首次查询差层','两历史 logits 最大差'],trace)
    text+=['## 序列分叉','',
      '每格按 LS/IP 给出至少一处不一致的页数，逐词含实际终止符。固定二问只记首词，后续自主问答独立运行。Reg 只检查首词。','']
    text+=_table(['组','单条/同批原生','原生/split','原生/shift','direct/split','direct/shift'],summary)
    if real:
        text+=['### 逐头偏置和零偏置','',
          '8 槽的原生与零偏置分支使用不同掩码形状。零偏置逐位检验、非零 nshift 的局部误差及相应序列检查分开。不能用同槽的 local_ok 取代完整轨迹检查。','']
        text+=_table(['组','掩码','原生/假','原生/端点','假/端点','零掩码差异页','假干预差',
                     '自移植偏置','ORIG 对已用掩码 FP32','两公式容差比'],real)
    if forks:
        text+=['### 每项首个分叉例','',
            '按旧清单选最早一页，词序号从 0 起。若第二问历史已不同，不把后续分歧视为同输入偏差。缺少详细钩子时不补推层号。','']
        text+=_table(['组','条件','分叉页数','首个页号','阶段','词序号','同提示','前二间隔','首层','首个差异点'],forks)
    if gates:
        text+=['## 分级','',
            '私有单布局不含两策略 H。主判级与补充原生偏置分别报告。严格联合要求两路都达到原生闭合。仍需主程序核对完整旧批、模型组和预设方向。','']
        text+=_table(['组','显式双实现','原生偏置','严格联合','原生序列','匹配序列','局部','关钩'],gates)
    if quality:
        text+=_table(['组','路径','D00','D10','D01','D11','I','H','Cα','Cm','逐页接近量','总体接近量'],quality)
    return '\n'.join(text)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=list(aa.STAGES))
    ap.add_argument('tags',choices=list(aa.TAGS),nargs='+')
    args=ap.parse_args()
    print(render([aa.collect(args.stage,t)for t in args.tags]))

