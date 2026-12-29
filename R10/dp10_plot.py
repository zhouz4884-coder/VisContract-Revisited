"""SVG bit-layout chart and source-level byte deltas. Only explicit R10 lock paths."""
from collections import Counter
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET
import csv
import io
import dp10 as d


def _vec(x):
    if isinstance(x,(list,tuple)) or getattr(x,'ndim',0)>0:return [d._integer(y) for y in x]
    return [d._integer(x)]


def _range(xs):
    a,b=min(xs),max(xs)
    return str(a) if a==b else f'{a}–{b}'


def _label(q,rate):
    return f'{q["tag"]}   /   {q["codec"].upper()}   /   {rate:.2f} 位'


def render(lock,price,N,total_bytes=None):
    """price = native BF16 K+V bytes per physical source, 4*H*d.

    N is the stored visual length or a list of measured lengths. total_bytes is
    optional: layout SHA -> total archive byte count(s) aligned to N. Without
    matched actual charge, the drawing explicitly labels deltas theoretical.
    """
    m=lock['meta'];tag=m['tag'];owner=m['owner'];glob=set(m['glob'])
    layouts=lock['layouts'];ref='CF_LS' if tag=='Q' else 'J'
    widths=m['width'];native=_vec(price);lengths=_vec(N)
    if len(widths)!=len(native) or not lengths or min(lengths)<1 or min(native)<1:
        raise ValueError('invalid N or native row widths')
    if native!=[min(native)*w for w in widths] or any(v%4 for v in native):
        raise ValueError('price should be native 4*H*d, consistent with exact width ratios')
    if any(v*n%32 for v in native for n in lengths):raise ValueError('non-integral one-bit amount')
    basis=layouts[ref]
    nsrc=len(basis)
    allrows=[];details=[]
    cap=m['cap']
    for label,lo in layouts.items():
        if label.startswith('B3_') or '_loo' in label:continue
        if d.paid(m,lo)!=cap:raise ValueError('unequal capacity')
        key=d.h(lo)
        actual=None if total_bytes is None or key not in total_bytes else _vec(total_bytes[key])
        if actual is not None and (len(actual)!=len(lengths) or min(actual)<1):
            raise ValueError('invalid lengths or total amounts')
        allrows.append(dict(label=label,lo=lo,key=key,actual=actual))
    measured=[r['actual'] for r in allrows if r['actual'] is not None]
    if measured and not all(x==measured[0] for x in measured):
        raise ValueError('archive lengths differ within a supposedly equal-price comparison')
    rows=sorted(allrows,key=lambda x:(x['label']!=ref,x['label']!='F',x['label']))
    counts=Counter(owner)
    sizes=[sum(v*n*(k+b)//32 for v,(k,b) in zip(native,basis)) for n in lengths]
    if measured and any(a<b for a,b in zip(measured[0],sizes)):
        raise ValueError('total archive smaller than its payload')
    left=212;step=50;height=64;top=181
    W=left+nsrc*step+248
    H=top+height*len(rows)+74
    blocks=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
            '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif}</style>']
    def rect(x,y,w,h,fill,rad=0):
        blocks.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{fill}"/>')
    def txt(x,y,s,size=13,color='#183949',bold=False,anchor='middle'):
        blocks.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')
    rect(0,0,W,H,'#f9fcfc')
    rect(0,0,W,88,'#153849')
    txt(25,36,_label(m,m['rate'])+'     物理源精度分配',23,'white',True,'start')
    txt(25,66,f'基准 {ref}     同一源仅计一次     净码额 {cap}     视觉位置 {_range(lengths)}     净码字节 {_range(sizes)}',14,'#b0d7d4',False,'start')
    txt(W-24,37,f'{len(measured)}/{len(rows)} 行有归档长度记录',15,'white',True,'end')
    txt(W-24,66,'按同页逐布局核对' if measured else '仅按价目计算',13,'#b0d7d4',False,'end')
    txt(24,117,'位宽相对基准',14,'#163749',True,'start')
    for j,(key,color,bg) in enumerate([('增加','#006563','#ceefea'),('减少','#90411e','#ffe3d2'),('不变','#425568','#eaf0f3')]):
        x=left+92*j
        rect(x,99,78,24,bg,5);txt(x+39,116,key,12,color,True)
    txt(left+305,116,'上 K、下 V    G 全局    L 局部    × 读层数',13,'#496879',False,'start')
    txt(24,165,'校准布局',14,'#284c5d',True,'start')
    txt(W-128,152,'归档总字节',14,'#284c5d',True)
    txt(W-128,170,'实际值或范围',11,'#4d6877')
    for i in range(nsrc):
        x=left+i*step+24
        color='#086f69' if i in glob else '#486174'
        txt(x,149,str(i),14,color,True)
        txt(x,167,('G' if i in glob else 'L')+f'×{counts[i]}',11,color)
    for row,data in enumerate(rows):
        y=top+row*height
        lo=data['lo'];name=data['label'];actual=data['actual']
        if row%2==0:rect(12,y,W-24,height,'#eef5f6',7)
        txt(24,y+29,name,15,'#113749',True,'start')
        txt(24,y+49,data['key'][:12],11,'#65808b',False,'start')
        dc=[0]*len(lengths)
        for i,(a,b) in enumerate(zip(lo,basis)):
            x=left+i*step
            for side,(u,v) in enumerate(zip(a,b)):
                fill,fg=('#ceefea','#006563') if u>v else ('#ffe3d2','#90411e') if u<v else ('#eaf0f3','#425568')
                rect(x+1,y+5+27*side,46,24,fill,4)
                sign='↑' if u>v else '↓' if u<v else ''
                txt(x+24,y+22+27*side,str(u)+sign,14,fg,u!=v)
            key_change=[native[i]*n*(a[0]-b[0])//32 for n in lengths]
            val_change=[native[i]*n*(a[1]-b[1])//32 for n in lengths]
            delta=[q+r for q,r in zip(key_change,val_change)]
            dc=[u+v for u,v in zip(dc,delta)]
            details.append(dict(tag=tag,codec=m['codec'],rate=m['rate'],method=name,base=ref,
                sha=data['key'],physical_source=i,global_key=int(i in glob),
                reader_layers=' '.join(map(str,[s for s,t in enumerate(owner) if t==i])),
                k=a[0],v=a[1],delta_k=a[0]-b[0],delta_v=a[1]-b[1],
                k_byte_change_min=min(key_change),k_byte_change_max=max(key_change),
                v_byte_change_min=min(val_change),v_byte_change_max=max(val_change),
                net_byte_change_min=min(delta),net_byte_change_max=max(delta),
                measured_total_min=min(actual) if actual else None,measured_total_max=max(actual) if actual else None))
        if any(dc):raise ValueError('action-dependent pricing cannot use this chart')
        txt(W-128,y+29,_range(actual) if actual else '未提供',15,'#12364a',True)
        txt(W-128,y+49,'净码差 0 B',12,'#5c7782')
    txt(24,H-34,'每源 K/V 字节变化由有效码位与视觉长度计算。固定头部、中心及尺度不参与位宽转移。逐源数值见同名 CSV。',13,'#3a6071',False,'start')
    blocks.append('</svg>')
    svg='\n'.join(blocks)
    ET.fromstring(svg)
    return svg,details


def plot(folder,price,N,total_bytes=None,dest=None):
    f=d.load(folder);svg,rows=render(f,price,N,total_bytes)
    m=f['meta'];base='layout_'+m['tag']+'_'+m['codec']+'_'+str(int(m['rate']*100))
    dst=d._safe_dir(folder if dest is None else dest,True)
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for ext,s in (('svg',svg.encode('utf8')),('csv',out.getvalue().encode('utf-8-sig'))):
        with (dst/(base+'.'+ext)).open('xb')as fp:fp.write(s)
    return str(dst/(base+'.svg'))

