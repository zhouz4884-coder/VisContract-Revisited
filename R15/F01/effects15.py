"""Paired utility differences with simultaneous paired bootstrap intervals."""
from pathlib import Path
import numpy as np,json
from matplotlib import pyplot as plt
from plot15 import fonts
D=Path(__file__).resolve().parent
def main():
 p=D/'public'
 master=json.loads((p/'new_stats.json').read_text())['primary']['columns']
 secondary=json.loads((p/'sensitivity.json').read_text())['columns']
 rows=[('E4B · 校准倍率下，固定 GG 相对几何选法',master['E_fixed_GG_minus_selected']),
       ('Qwen · 两种倍率，联合选法相对单侧选法',master['Q_RV_minus_R']),
       ('E4B · 单位倍率，GG 相对 GL',secondary['E_unit_GG_minus_GL']),
       ('Qwen · 校准倍率，整步相对半步',secondary['Q_actual_full_minus_half']),
       ('Qwen · 校准倍率，半步相对邻近对照',secondary['Q_actual_R_minus_dKN'])]
 plt.rcParams.update({'font.family':['Arial','DejaVu Sans',fonts()],'font.size':12,'axes.spines.top':False,
                      'axes.spines.right':False,'pdf.fonttype':42,'axes.unicode_minus':False})
 fig=plt.figure(figsize=(12.4,6.45))
 dark='#16364A';gray='#476176';blue='#145999';teal='#247D73'
 fig.text(.04,.921,'选错读法，实际会损失多少分？',color=dark,weight='bold',fontsize=21)
 fig.text(.04,.857,'96 份新财报的双问分数差。正值表示前一项读法得分更高，横线为所在比较组的 95% 同时区间。',color=gray,fontsize=13)
 ax=fig.add_axes([.448,.195,.492,.58]);ax.set_ylim(0,6.75);ax.set_xlim(-14,30)
 ax.set_yticks([]);ax.spines['left'].set_visible(False);ax.spines['bottom'].set_color('#7490A0')
 ax.axvline(0,lw=1.65,color='#637986',zorder=1)
 for i,((label,r),y) in enumerate(zip(rows,(5.76,4.78,2.82,1.84,.86))):
  left,right=r['simultaneous95'];x=r['mean'];color=blue if i<2 else teal
  ax.errorbar(x,y,xerr=[[x-left],[right-x]],fmt='o' if i<2 else 's',color=color,lw=2.6,
              capsize=4,capthick=1.6,markersize=8,zorder=3)
  ax.text(-.83,y,label,ha='left',va='center',transform=ax.get_yaxis_transform(),color=dark,fontsize=12.2)
  ax.text(right+.72,y,f'{x:+.2f}',ha='left',va='center',color=color,weight='bold',fontsize=12)
 for lab,y,c in [('预先指定的两项主比较',6.56,blue),('补充分析，选自 67 项对照',3.64,teal)]:
  ax.text(-.83,y,lab,va='center',color=c,weight='bold',transform=ax.get_yaxis_transform(),fontsize=13)
 ax.set_xticks(np.arange(-10,30,5));ax.tick_params(colors=gray)
 ax.set_xlabel('双问 U 差值',color=dark)
 ax.plot([-.83,1],[4.18,4.18],transform=ax.get_yaxis_transform(),clip_on=False,lw=1,color='#C7D4DD')
 fig.text(.04,.038,'主比较与补充分析分开校正。两项主比较的区间均跨零。校准倍率为 E4B 1.25、Qwen 1.75，单位倍率为 1。',fontsize=11,color=gray)
 fig.savefig(D/'effects.png',dpi=180)
 fig.savefig(D/'effects.pdf',metadata={'CreationDate':None,'ModDate':None})
 if __import__('sys').argv[1:]==['--preview']:fig.savefig(D.parent/'_link'/'preview2.png',dpi=95)
 plt.close(fig)
if __name__=='__main__':main()
