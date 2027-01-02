"""Figure contract. Report-level quantitative grid, 183 by 125 mm.
a measures error attribution and its conditional change. b and c diagnose
the dependence on the start of the three-row group. d shows real-field
sensitivity and a size-matched control. Regenerate with Python + Matplotlib,
Microsoft YaHei or Noto Sans CJK SC. No image sources or manual retouching.
"""
from pathlib import Path
import json,csv,sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names
from matplotlib.lines import Line2D
from recompute import stratified,read
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
font=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei'] if x in get_font_names())
mpl.rcParams.update({'font.family':font,'font.size':7.1,'axes.spines.right':False,'axes.spines.top':False,
    'axes.linewidth':.65,'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,
    'legend.frameon':False,'axes.labelcolor':'#293549','xtick.color':'#293549','ytick.color':'#293549',
    'text.color':'#172942','axes.edgecolor':'#727d8a','svg.hashsalt':'r17-formal'})
models='QEL'
labels=['Qwen2.5-VL 7B','Gemma 4 E4B','Llama 3.1 8B']
colors=['#135a88','#b14a16','#367b56']
shapes=['o','s','^']
fields={'a':['11.A','10.A_focus','11-01.A_focus'],'d':['00.acc','full.acc','full_ctrl.acc','full_repair.acc']}
source=[]
for t in models:
    d=ROOT/'results'/t
    for a,cols in fields.items():
        sm=read(d/('natural' if a=='d' else 'letter')/'summary.json')
        for j,k in enumerate(cols):
            r=sm['metrics'][k]
            source.append(dict(panel=a,model=t,x=j+1,metric=k,n=sm['n_clusters'],mean=100*r['mean'],lower=100*r['ci95'][0],upper=100*r['ci95'][1]))
    for row in stratified(d/'letter'):
        k=row['key']
        if k in ('11.A','fix.selective'):
            source.append(dict(panel='b' if k=='11.A' else 'c',model=t,x=row['start'],metric=k,n=row['n'],mean=100*row['mean'],lower=100*row['low'],upper=100*row['high']))
with (OUT/'address.csv').open('w',encoding='utf8',newline='')as fp:
    w=csv.DictWriter(fp,fieldnames=list(source[0]),lineterminator='\n')
    w.writeheader();w.writerows(source)
fig=plt.figure(figsize=(183/25.4,125/25.4),facecolor='white')
handles=[Line2D([],[],lw=1.1,color=c,marker=m,ms=4.8,label=l)for l,m,c in zip(labels,shapes,colors)]
fig.legend(handles=handles,loc='upper center',ncol=3,bbox_to_anchor=(.514,.994),columnspacing=3,
           fontsize=7.7,borderaxespad=.2,handlelength=2.1)
names=['错误去向与单个 K 的作用','预测错值随记录组位置变化','修复目标题相对其余问题的净收益','数据库衍生任务的完整回答']
axes_labels=['定向效应（百分点）','定向效应（百分点）','选择性恢复（百分点）','正确率（%）']
lab=[['六个 K','单个 K\n其余原生','单个 K\n其余错配'],['1–3','2–4','3–5','4–6'],['1–3','2–4','3–5','4–6'],['原生','换整段','补其他 K','补值位 K']]
for i,a in enumerate("abcd"):
    ax=fig.add_axes([.092+.495*(i%2),.586-.452*(i//2),.378,.279])
    ax.text(-.19,1.091,a,fontsize=10,weight='bold',transform=ax.transAxes)
    ax.text(-.052,1.091,names[i],fontsize=8.3,weight='bold',transform=ax.transAxes)
    ax.set_axisbelow(True);ax.yaxis.grid(True,color='#e0e6ec',lw=.55)
    ax.axhline(0,lw=.65,color='#657994',zorder=1)
    ax.set_ylabel(axes_labels[i],labelpad=3)
    if i in (1,2):ax.set_xlabel('活动记录在六行前表中的位置',labelpad=3)
    for b,t in enumerate(models):
        z=[r for r in source if r['model']==t and r['panel']==a]
        x,y,l,h=np.array([[r[k]for k in ('x','mean','lower','upper')]for r in z]).T
        assert np.all(l<=y+1e-9) and np.all(h>=y-1e-9)
        ax.errorbar(x+(b-1)*(.115 if i in (1,2) else .175),y,yerr=np.maximum([y-l,h-y],0),
           color=colors[b],fmt=shapes[b],lw=1.05,ls=['-','--',':'][b] if i in (1,2) else 'none',ms=4,
           mec='white',mew=.45,elinewidth=.88,capsize=2.3,zorder=4-b)
    if i==3:ax.text(.5,.135,'Llama 原协议全部超长',ha='center',transform=ax.transAxes,fontsize=6.55,color=colors[2])
    ax.set_xticks(np.arange(1,len(lab[i])+1),lab[i])
    ax.set_xlim(.49,len(lab[i])+.51)
    error=[p for p in source if p['panel']==a]
    lo=min(min(v['lower'] for v in error),0)
    hi=max(v['upper']for v in error)
    step=10 if i==0 else (20 if i in (1,2) else 25)
    ax.set_ylim(lo-0.3*step,hi+0.22*step)
    ax.set_yticks(np.arange(np.ceil((lo-.15*step)/step),np.floor((hi+.1*step)/step)+1)*step)
    ax.tick_params(length=2,width=.6,pad=2.8)
fig.text(.515,.016,'点为组平均，误差线为配对重采样 95% 区间。a 为 96 组，b、c 每档 24 组（事后分层），d 为 42 个数据库簇。',ha='center',fontsize=6.55,color='#455772')
for suffix in ['png','svg','pdf']:
    fig.savefig(OUT/('address.'+suffix),dpi=205,metadata={'Date':None} if suffix=='svg' else None)
plt.close(fig)
