"""Diagnostic only. Input: immutable offline CPU tables. Units: nats and U."""
import sys,matplotlib
matplotlib.use("Agg")
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.ticker as mt
import numpy as np,pandas as pd
def plot(path):
    d=Path(path)
    f=Path("C:/Windows/Fonts/msyh.ttc")
    if f.exists():matplotlib.rcParams['font.family']=FontProperties(fname=f).get_name()
    else:matplotlib.rcParams['font.family']=['Noto Sans CJK SC','DejaVu Sans']
    navy='#163648';orange='#c4561d';teal='#007d76';muted='#516779'
    matplotlib.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b8c6ca','xtick.color':navy,'ytick.color':navy,'axes.unicode_minus':False,'svg.hashsalt':'r9'})
    a=pd.read_csv(d/'fixed.csv')
    n=a.query("split=='dev' and name=='N'")
    t=pd.read_csv(d/'path.csv').query("corpus=='Dev' and table=='N'").set_index('lock')
    q=pd.read_csv(d/'side_quality.csv').pivot(index='method',columns='group',values='U')
    fig,axes=plt.subplots(1,3,figsize=(13.,4.9),gridspec_kw={'width_ratios':[1,1.1,1.18]})
    fig.subplots_adjust(left=.06,right=.98,top=.74,bottom=.25,wspace=.40)
    fig.text(.035,.923,'同一份视觉缓存，三个层次的检验',fontsize=18,weight='bold',color=navy)
    fig.text(.035,.847,'Gemma 4 E2B    /    旧开发文档    /    每页两次真实提问    /    逐页单独运行',fontsize=10.5,color=muted)
    for ax in axes:
        ax.tick_params(axis='both',length=0,pad=5)
        ax.grid(axis='y',color='#e1e9eb',lw=.8)
        ax.set_axisbelow(True)
    L=axes[0];x=np.array([0.,1.])
    y=n.g0.mean()
    for name,label,ls,cl in [('g1_CH','路径修正','--',orange),('g1_CG','精确几何',':',teal),('g1','四格真值','-',navy)]:
        v=n[name].mean()
        L.plot(x,[y,v],ls,lw=2.2,c=cl,label=label,marker='o' if ls=='-'else 'None')
    L.set(xlim=(-.09,1.1),xticks=x,xticklabels=['S 为 4/4','S 为 5/5'])
    L.set_title('A   换上游布局后的 KL 差',loc='left',color=navy,pad=14)
    L.legend(frameon=False,ncol=1,fontsize=8.5,loc='upper left')
    L.yaxis.set_major_formatter(mt.FormatStrFormatter('%.3f'))
    ax=axes[1];tags=['raw','early','q','late']
    bars=t.loc[tags]
    yy=bars.R.to_numpy();z=np.arange(len(yy))
    ax.axhline(0,lw=.7,color=muted)
    ax.errorbar(z,yy,yerr=np.stack([yy-bars.R_lo,bars.R_hi-yy]),fmt='none',ecolor=muted,elinewidth=1.1,capsize=3)
    ax.scatter(z,yy,c=[navy,teal,orange,muted],s=34,zorder=3)
    ax.set(xticks=z,xticklabels=['自然','锁早读','锁查询','锁后读'],xlim=(-.5,3.5))
    ax.set_title('B   几何项以外的残差 R',loc='left',color=navy,pad=14)
    ax.yaxis.set_major_formatter(mt.FormatStrFormatter('%.3f'))
    ax=axes[2];xx=np.arange(5);idx=['C0','CC','CC2','Flip','floor_k']
    for col,cl,s,label in [('Dev',navy,-1,'开发 24 页'),('Side',teal,1,'复查 24 页')]:
        yy=q.loc[idx,col].to_numpy()
        ax.bar(xx+s*.185,yy,width=.34,color=cl,label=label)
    ax.set(xticks=xx,xticklabels=['旧规则','一轮','两轮','仅换 9','K 下限'],ylim=(0,90))
    ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=8.3)
    ax.set_title('C   自主双问得分 U',loc='left',color=navy,pad=14)
    fig.text(.035,.094,'A、B 为 N 表的共同教师历史，单位是自然对数。两种预测接近重合。B 的线段为按 24 个父文档重抽的 95% 描述区间。',color=muted,fontsize=9)
    fig.text(.035,.041,'C 的所有布局均为 1.50 位。U 取每页首问与自主次问中较低的分数。开发与复查都属于 R8 已使用数据。',color=muted,fontsize=9)
    fig.savefig(d/'diagnostic.svg',metadata={'Date':None})
    fig.savefig(d/'diagnostic.png',dpi=145)
if __name__=='__main__':plot(sys.argv[1])