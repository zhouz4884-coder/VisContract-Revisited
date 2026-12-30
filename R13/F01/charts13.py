"""Descriptive rendering of the locked tables only, no refitting."""
from pathlib import Path
import pandas as pd, numpy as np, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
base=Path(__file__).resolve().parent
data=base/'stats'/'results'
font=Path(os.environ.get('R13_FONT','C:/Windows/Fonts/msyh.ttc'))
if not font.exists():raise ValueError('Set R13_FONT to a CJK font file')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False,
                     'figure.facecolor':'white','axes.facecolor':'white','font.size':11})
dark='#152638';grey='#4B5F73';light='#DBE5EE';teal='#00766E';blue='#2D5EA6';gold='#AC5325'
def clean(ax):
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(axis='both',length=0,labelcolor=grey,pad=7)
def label(f,x,y,s,c=dark,n=12,b=False):
    f.text(x,y,s,fontsize=n,color=c,weight='bold' if b else 'normal',ha='left',va='center')
tab=pd.read_csv(base/'supplement'/'tie_intervals.csv')
fig=plt.figure(figsize=(12,6.2))
label(fig,.035,.935,'借用高位排序后，哪一项经得起并列规则变化？',n=20,b=True)
label(fig,.035,.868,'点为 48 份父文档的配对均值，横线为六项同时 95% 区间。虚线标记 0 U。',grey,11)
ax=fig.add_axes([.33,.185,.40,.596]);clean(ax)
ax.set_xlim(-5.4,26);ax.set_ylim(-.5,7.9)
ax.set_xticks([-5,0,5,10,15,20,25]);ax.set_yticks([])
ax.grid(axis='x',color=light,lw=.7)
ax.axvline(0,linestyle=(0,(4,3)),color=grey,lw=1.1)
label(fig,.035,.806,'对照与处理',grey,10,True);label(fig,.76,.806,'效应与同时区间（U）',grey,10,True)
for y,fam,side,metric,title in [
(7.35,'G','canonical','g_L','Gemma    低位借序'),
(6.4,'G','canonical','g_H','Gemma    高位失序代价'),
(5.45,'G','canonical','LLH-CL','Gemma    借序相对逆置换'),
(4.10,'Q','canonical','g_L','Qwen      低位借序'),
(3.15,'Q','canonical','g_H','Qwen      高位失序代价'),
(2.20,'Q','canonical','LLH-CL','Qwen      借序相对逆置换'),
(.91,'Q','L','g_H','Qwen      高位失序代价 · 反转低位并列'),
(-.02,'Q','L','LLH-CL','Qwen      相对逆置换 · 反转低位并列')]:
    row=tab[(tab.side==side)&(tab.key==fam+'.'+metric)].iloc[0];a,l,h=row['mean'],row.lo,row.hi
    col=(teal if fam=='G' else blue) if side=='canonical' else gold
    ax.errorbar(a,y,xerr=[[a-l],[h-a]],marker='o',markersize=6,color=col,elinewidth=2.1,capsize=3)
    yy=.185+(y+.5)/8.4*.596
    label(fig,.035,yy,title,col,10.7)
    label(fig,.76,yy,f'{a:+.2f}    [{l:.2f},  {h:.2f}]',col,11,b=True)
label(fig,.035,.067,'反转仅改变同分位置的先后。Qwen 低位借序的点估计不变，另两项的区间下界降至 0 以下。',grey,11)
fig.savefig(base/'effects.png',dpi=175)
plt.close(fig)
p=json.loads((data/'predictions.json').read_text(encoding='utf8'))
fig=plt.figure(figsize=(12,5.7))
label(fig,.04,.93,'谁能预报借排序带来的答题变化？',n=20,b=True)
label(fig,.04,.857,'两批文档互作留出集，先按模型计算绝对误差再等权。数值越低越好。',grey,11)
names=['预测零变化','局部有符号改善','只看位移大小','首位是否改变','末端 KL 改善']
keys=['zero','B_F','d2','top1','KL_out']
for g,name,xx,col in [('G','四款 Gemma 等权',.19,teal),('Q','Qwen2.5-VL-7B',.61,blue)]:
    ax=fig.add_axes([xx,.25,.33,.46]);clean(ax)
    label(fig,xx,.769,name,col,13,True)
    vals=[p['descriptions']['group_'+g][k]['mae'] for k in keys]
    ax.set_xlim(0,24);ax.set_ylim(-.6,4.6);ax.set_xticks([0,5,10,15,20])
    ax.set_yticks(range(5),names[::-1] if g=='G' else ['']*5)
    ax.set_axisbelow(True);ax.grid(axis='x',color=light,lw=.65)
    ax.barh(np.arange(4,-1,-1),vals,height=.57,color=[dark,col,'#91A9BE','#A8BCCE','#A8BCCE'])
    for i,v in enumerate(vals):ax.text(v+.4,4-i,f'{v:.2f}',color=dark,va='center',fontsize=10)
    r=p['groups'][g]
    label(fig,xx,.13,f"相对只看位移改善 {r['mean']:.2f}  [{r['lo']:.2f}, {r['hi']:.2f}]",col,10)
label(fig,.04,.05,'有符号指标的增量均未通过同时区间判据，两个模型组都输给了简单的零变化预测。单位为 U。',grey,10)
fig.savefig(base/'prediction.png',dpi=175)
