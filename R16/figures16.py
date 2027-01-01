"""Quantitative panels for the Chinese R16 report, from the released aggregates."""
import numpy as np, json, csv, os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
z=Path(__file__).resolve().parent
root=z/'results'
out=z/'figures';out.mkdir(exist_ok=True)
available={f.name for f in font_manager.fontManager.ttflist}
font=next((n for n in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans CN','SimHei')if n in available),None)
if not font:raise RuntimeError('Install Microsoft YaHei or Noto Sans CJK SC for the Chinese labels')
ink='#192c3b';gray='#465B6B';grid='#dfe5e9';colors=dict(Q='#095d82',E='#a64816',L='#227563')
marks=dict(Q='o',E='s',L='D')
mpl.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':7.5,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6,
                     'axes.edgecolor':grid,'xtick.major.size':2.3,'ytick.major.size':0,'figure.facecolor':'white'})
read=lambda p:json.loads(p.read_bytes())
def save(fig,name,rows):
    for ext in ['svg','pdf','png']:fig.savefig(out/(name+'.'+ext),dpi=300 if ext=='png'else 450)
    fig.savefig(out/(name+'_review.png'),dpi=152)
    plt.close(fig)
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:csv.writer(f).writerows(rows)
def main():
    models={'Q':'Qwen2.5-VL-7B','E':'Gemma 4 E4B','L':'Llama 3.1 8B'}
    panels={'dev_text':'开发文本','xfer_text':'新实体','xfer_reword':'改写问题','xfer_image':'图文混合'}
    data=[]
    for k,n in panels.items():
        for t,model in models.items():
            f=root/t/k/'primary.json'
            if f.exists():data.append((k,t,read(f)))
    assert len(data)==11
    fig=plt.figure(figsize=(7.4,4.68))
    fig.text(.017,.956,'三种主干在位置冲突和指定转向上表现一致',weight='bold',fontsize=11)
    fig.text(.017,.905,'各点为父块配对均值，横线为 98.33% 区间。单位为百分点，三列横轴尺度不同。',color=gray)
    axset=[fig.add_axes(rect)for rect in [[.306,.193,.215,.61],[.562,.193,.185,.61],[.797,.193,.18,.61]]]
    Y=[11.6,10.6,9.6,8.05,7.05,6.05,4.5,3.5,2.5,.95,-.05]
    titles=['a   写入效应差','b   K 相对 V 转向','c   等曝光 G − A']
    rows=[['model','panel','parents','contrast','effect_pp','lo_pp','hi_pp','degenerate']]
    for j,(key,ax,tit,lims,ticks)in enumerate(zip(['H1_W','H2_K','H3_G'],axset,titles,[(-4,79),(-2,34),(-2.35,2.35)],[[0,20,40,60],[0,10,20,30],[-2,-1,0,1,2]])):
        ax.set(xlim=lims,ylim=(-.75,12.35),yticks=[],xticks=ticks)
        ax.set_title(tit,loc='left',weight='bold',fontsize=8,pad=6)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.5)
        ax.axvline(0,color='#7f909a',lw=.7)
        for y in (8.83,5.28,1.73):ax.axhline(y,color=grid,lw=.52)
        for pos,(name,t,d)in zip(Y,data):
            a=d['estimates'][key];x=a['mean']*100;lo,hi=np.array(a['interval'])*100
            color=colors[t]
            ax.hlines(pos,lo,hi,lw=1.15,color=color)
            ax.plot(x,pos,marker=marks[t],color=color,ms=4,markeredgewidth=.9,mfc='white' if a['degenerate']else color)
            fy=.193+.61*(pos+.75)/13.1
            if j==0:
                fig.text(.288,fy,models[t],color=color,ha='right',va='center',fontsize=7.0)
                if t=='Q':
                    fig.text(.017,fy,panels[name],weight='bold',va='center',fontsize=7.4)
                    fig.text(.017,fy-.044,'n = '+str(d['n_parents']),color=gray,va='center',fontsize=7)
            rows.append([t,name,d['n_parents'],key,x,lo,hi,a['degenerate']])
    fig.text(.017,.087,'写入效应差为冲突题的写入增益减去一致题的增益。K 与 V 比较完整短答命中供体答案的概率。',fontsize=7.1)
    fig.text(.017,.042,'空心点表示重抽区间退化。混合输入使用图片人物表和文字数字表。迁移面板共享 96 个父块。',fontsize=7.1,color=gray)
    save(fig,'primary',rows)
    fig=plt.figure(figsize=(7.4,3.92))
    fig.text(.018,.941,'只恢复数字位置的 K，冲突题能恢复多少？',fontsize=11,weight='bold')
    spec=[('W0','隔离写入','#98A8B0'),('N','正常写入','#16648A'),('Restore','隔离后补 K','#21816B'),('Erase','正常写入后换回隔离 K','#BD6726')]
    rows=[['model','condition','correct','n','percent']]
    for j,(t,model)in enumerate(models.items()):
        ax=fig.add_axes([.068+j*.322,.305,.271,.48])
        ax.set_title(model,fontsize=8.2,weight='bold',loc='left',pad=7)
        ax.set(ylim=(0,115),xlim=(-.6,3.6),yticks=[0,25,50,75,100],xticks=[])
        if j:ax.set_yticklabels([])
        else:ax.set_ylabel('冲突题完整正确率（%）',labelpad=3)
        ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.55)
        a=read(root/t/'dev_text'/'secondary.json')['deep']['arms']
        for i,(k,name,color)in enumerate(spec):
            d=a[k]['conflict'];h=d['fg']*100/d['focus_n']
            ax.bar(i,h,width=.69,color=color)
            ax.text(i,h+2.5,f'{h:.1f}',ha='center',fontsize=7.1)
            rows.append([t,k,d['fg'],d['focus_n'],h])
    fig.legend(handles=[Patch(color=c,label=name)for k,name,c in spec],ncol=4,loc='lower center',bbox_to_anchor=(.51,.168),frameon=False,fontsize=7.2,handlelength=1.15)
    fig.text(.018,.105,'同一批 48 个深测父块，每种条件含 384 个焦点冲突问题。各柱为完整短答正确数除以题数。',fontsize=7.2)
    fig.text(.018,.049,'仅在第二张表的四个数字词元处移植 K，其余缓存保持受体状态。该干预使用了额外的供体信息。',fontsize=7.1,color=gray)
    save(fig,'restore',rows)
    fig=plt.figure(figsize=(7.4,4.25))
    fig.text(.017,.949,'在写入时改变盒号，比只换人名更能引导后续错答',weight='bold',fontsize=10.9)
    fig.text(.017,.895,'只移植后表中数字位置的 K，提问时第一张表和问题都不变。纵向分组按供体的第一张表如何变化。',color=gray,fontsize=7.3)
    axs=[fig.add_axes([.191+j*.271,.249,.245,.543])for j in range(3)]
    keys=['native','person','symbol','both','foreign','foreign_swap','constant']
    desc=['同源基线','只换人名','只换盒号','两者都换','无关人名','无关人名再换盒号','盒号全部相同']
    y=[7,6,5,4,2.55,1.55,.55]
    rows=[['model','donor','n','specified_foil_hits','percent','lo95','hi95']]
    for j,(t,model)in enumerate(models.items()):
        ax=axs[j]
        ax.set_title(model,weight='bold',fontsize=8.2,pad=7)
        ax.set(xlim=(-1.6,40.8),ylim=(-.1,7.7),xticks=[0,10,20,30],yticks=y,yticklabels=desc if j==0 else ['']*len(y))
        ax.set_axisbelow(True);ax.grid(axis='x',lw=.6,color=grid)
        ax.axhline(3.26,color='#b6c0cc',lw=.65,ls='--')
        outcomes=read(z/'formal'/('factor_analysis_'+t+'.json'))['estimates']
        for ypos,k in zip(y,keys):
            est=outcomes[k+'_foil']
            v=est['mean']*100
            lo,hi=np.array(est['ci95'])*100
            col=colors[t]if k in ('symbol','both','foreign_swap')else '#72818d'
            ax.hlines(ypos,lo,hi,lw=1.3,color=col)
            ax.plot(v,ypos,marker=marks[t],ms=4.2,mec=col,mfc='white' if est['degenerate'] else col)
            ax.text(hi+1.2,ypos,f'{v:.1f}',fontsize=6.7,color=col,va='center')
            rows.append([t,k,768,round(v*7.68),v,lo,hi])
    fig.text(.575,.164,'命中事先指定的错误数字（%）',ha='center',fontsize=7.5,weight='bold')
    fig.text(.017,.094,'每组 48 个深测父块、768 道焦点题。点是完整短答命中率，横线为按父块重抽的 95% 区间，空心点表示区间退化。',fontsize=7.0)
    fig.text(.017,.045,'事后诊断。人名和盒号同时交换时，供体的最终事实不变。三种模型始终使用相同的错误目标定义。',fontsize=7.0,color=gray)
    save(fig,'donor',rows)
if __name__=='__main__':main()
