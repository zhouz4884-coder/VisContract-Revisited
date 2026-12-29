"""Exploratory direct contrasts. Equal weights per parent. No treatment selection."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np,pandas as pd,sys
p=Path(sys.argv[1]);f=Path('C:/Windows/Fonts/msyh.ttc')
if f.exists():matplotlib.rcParams['font.family']=FontProperties(fname=f).get_name()
else:matplotlib.rcParams['font.family']=['Noto Sans CJK SC','DejaVu Sans']
navy='#143346';teal='#007671';warm='#b86222';muted='#436175'
matplotlib.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b8c6ca','xtick.color':navy,'ytick.color':navy,'axes.unicode_minus':False,'svg.hashsalt':'R9 gain effects'})
q=pd.read_csv(p/'contrasts.csv')
q=q.loc[(q.metric=='U')&(q.rate==1.25)].set_index(['ref','group'])
old=pd.read_csv('gain_tables/pairs.csv');old=old.loc[(old['first']=='low_ip')&(old.second=='low_ls')].set_index('model')
groups=['B','E','N','M'];labels=['4 E2B','4 E4B','3n E2B','3n E4B']
fig,axs=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1,1.15]})
fig.subplots_adjust(left=.112,right=.971,bottom=.26,top=.74,wspace=.34)
fig.text(.037,.913,'全局 K 需要几位，取决于怎样还原它吗？',size=17,color=navy,weight='bold')
fig.text(.037,.843,'每个检查点 24 个父文档    /    1.25 净位    /    同批真实双问    /    横轴是较差一轮得分的变化，越靠右越好',color=muted)
for ax,title in zip(axs,['A   原布局不变，校正 K 增益的效果','B   给全局 K 设置两位下限的效果']):
    ax.set_title(title,loc='left',color=navy,pad=15,fontsize=11)
    ax.axvline(0,c=navy,lw=.85);ax.set_yticks(np.arange(4),labels);ax.set_ylim(3.6,-.62);ax.set_xlim(-26,70)
    ax.grid(axis='x',color='#e3e9eb',lw=.9);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
def point(x,lo,hi,y,ax,color,marker):
    ax.plot([lo,hi],[y,y],c=color,lw=1.6);ax.scatter([x],[y],s=31,c=color,marker=marker,zorder=3)
    ax.annotate(f'{x:+.1f}',(hi,y),xytext=(4,0),textcoords='offset points',ha='left',va='center',color=color,fontsize=8.5)
for y,k in enumerate(groups):
    a=old.loc[k]
    point(a.U,a.U_lo,a.U_hi,y,axs[0],teal,'o')
    for name,dy,color,mark in [('bare',-.155,warm,'s'),('adjusted',.155,teal,'o')]:
        row=q.loc[(name,k)]
        point(row['size'],row.size_lo,row.size_hi,y+dy,axs[1],color,mark)
fig.text(.112,.124,'A 使用首批旧文档。B 使用另一批旧文档。',size=9,color=muted)
fig.text(.57,.124,'■  原增益',color=warm,size=9.5)
fig.text(.70,.124,'●  校正后',color=teal,size=9.5)
fig.text(.112,.053,'线段为按父文档配对重抽的单项 95% 描述区间。跨模型共用同一批页面，不能当作独立重复。',size=9,color=muted)
fig.savefig(p/'effects.png',dpi=155);fig.savefig(p/'effects.svg',metadata={'Date':None})