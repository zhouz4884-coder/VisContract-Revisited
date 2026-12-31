"""Rebuild the two control panels from fixed, anonymous layer records."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties,findfont
D=Path(__file__).resolve().parent
def fonts():
 for name in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans CN','PingFang SC','SimHei']:
  try:
   findfont(FontProperties(family=name),fallback_to_default=False)
   return name
  except ValueError:pass
 raise ValueError('Use a system Chinese font, e.g. Noto Sans CJK SC')
def plot():
 plt.rcParams.update({'font.family':['Arial','DejaVu Sans',fonts()],'font.size':12,'axes.spines.right':False,
                      'axes.spines.top':False,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.linewidth':1.0})
 fig=plt.figure(figsize=(12.5,7.85),facecolor='white')
 dark='#192F43';gray='#465D70';red='#A4372E';blue='#116394'
 fig.text(.035,.944,'同一份缓存，为什么不同读取层的方向会相反？',fontsize=21,weight='bold',color=dark)
 fig.text(.035,.893,'把评分参考中的 V 从解码值换回原始值，观察它如何改变对某个注意力动作的偏好。',color=gray,fontsize=13)
 for pos,c,t in ((.035,blue,'正值  更支持目标动作'),(.29,red,'负值  更不支持目标动作')):
  fig.add_artist(Rectangle((pos,.828),.018,.024,color=c,transform=fig.transFigure))
  fig.text(pos+.026,.831,t,fontsize=11.5,color=dark)
 fig.text(.6,.831,'每个色块代表一页在一层的结果，数字为正值计数。',color=gray,fontsize=11)
 mats={}
 for tag in ['B','Q']:
  obj=json.loads((D/'public'/f'xi_{tag}.json').read_text(encoding='utf8'))
  mats[tag]={(r['layer'],r['j']):r for r in obj['rows']}
 for tag,title,x,width,layers in [('B','Gemma 4 E2B  ·  同一物理源 14',.258,.218,[14,19,24,29,34]),('Q','Qwen2.5-VL-7B  ·  全部读取层',.558,.358,range(28))]:
  fig.text(x,.762,title,weight='bold',fontsize=12.2,color=dark)
  for i,(method,view,name,sub) in enumerate([
    ('temperature','actual','原来各头的修正','按折拟合，各头可变尖或变平'),
    ('sharp','actual','统一将注意力调尖','保留 V 解码增益 1.75'),
    ('sharp','unit','统一朝变尖方向','只把 V 增益调回 1')]):
   y=.556-.206*i
   if tag=='B':
    fig.text(.035,y+.094,name,weight='bold',color=dark,fontsize=14)
    fig.text(.035,y+.048,sub,color=gray,fontsize=11.6)
   M=np.array([[mats[tag][l,j]['post'][view][method]['xi'] for l in layers]for j in range(12)])
   ax=fig.add_axes([x,y,width,.15])
   ax.pcolormesh(np.sign(M),cmap=ListedColormap([red,'#D0D4D7',blue]),norm=BoundaryNorm([-1.5,-.5,.5,1.5],3),edgecolors='white',linewidth=.4)
   ax.set_ylim(12,0);ax.set_yticks([])
   xt=list(range(5)) if tag=='B' else [0,1,4,8,12,16,20,24,27]
   ax.set_xticks([a+.5 for a in xt],[str(layers[a]) for a in xt],fontsize=10,color=gray)
   ax.tick_params(length=0,pad=3)
   for side in ax.spines.values():side.set_visible(False)
   count=int((M>0).sum())
   ax.text(1.022,.5,f'{count}/{M.size}',ha='left',va='center',transform=ax.transAxes,color=dark,fontsize=10.4,weight='bold')
 fig.text(.035,.066,'横轴为从 0 开始的层号，纵向为同一批 12 份校准文档。两图的蓝红只表示偏好变化的方向。',fontsize=11,color=gray)
 fig.text(.035,.027,'固定当前低位查询和图文总量，测量输出投影后的局部差异。该方向不代表某个动作最终胜出或答案一定改变。',fontsize=11,color=gray)
 fig.savefig(D/'direction.png',dpi=190)
 fig.savefig(D/'direction.pdf',metadata={'CreationDate':None,'ModDate':None})
 if __import__('sys').argv[1:]==['--preview']:fig.savefig(D.parent/'_link'/'preview.png',dpi=94)
 plt.close(fig)
if __name__=='__main__':plot()
