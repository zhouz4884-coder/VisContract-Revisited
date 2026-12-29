"""Two evidence figures built solely from measured outcomes."""
from offline10 import *
from matplotlib.font_manager import FontProperties
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd
navy='#163746';brown='#B14C25';teal='#007772';gray='#4c6474';violet='#635687'
def points(g,d):
    f=Path('C:/Windows/Fonts/msyh.ttc')
    if f.exists():matplotlib.rcParams['font.family']=FontProperties(fname=f).get_name()
    else:matplotlib.rcParams['font.family']=['Noto Sans CJK SC','DejaVu Sans']
    matplotlib.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3cfd4',
         'xtick.color':navy,'ytick.color':navy,'axes.unicode_minus':False,'svg.hashsalt':'R10fig','axes.labelcolor':navy})
    tags=['B','E','N','M'];labs=['4 E2B','4 E4B','3n E2B','3n E4B']
    def base(title,sub,footer,widths,n):
        fig,axs=plt.subplots(1,n,figsize=(13.,4.9),gridspec_kw={'width_ratios':widths})
        fig.subplots_adjust(left=.068,right=.976,top=.695,bottom=.24,wspace=.35 if n==3 else .25)
        fig.text(.034,.91,title,fontsize=17,color=navy,weight='bold')
        fig.text(.034,.82,sub,fontsize=10,color=gray)
        fig.text(.034,.047,footer,fontsize=9,color=gray)
        for ax in axs:
            ax.grid(axis='y',color='#e3eaec',lw=.9);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
        return fig,axs
    def saveit(fig,n):
        fig.savefig(d/(n+'.png'),dpi=164);fig.savefig(d/(n+'.svg'),metadata={'Date':None});plt.close(fig)
    fig,(ax,ay)=base('同一份图像，保护 K 的收益如何变化','左图为匹配批量的自主双问 U，右图为两套布局的首答或次答发生分叉的次数。每个检查点 48 份旧文档，主档 1.25 位。','LS、NORM、IP 分别为最小重建误差、保范数和内积校正。分叉以同形状原生端点为参照。每份文档有 J/F 两个布局、LS/IP 两个端点。',[1.,1.35],2)
    means=[];errors=[]
    for t in tags:
        for j in range(48):
            q=rd(S/('Second'+t)/f'i{j:04d}.json');e=rd(S/('Fix'+t)/f'i{j:04d}.json')
            y=q['results']['1.25']
            for group in 'JF':
                for k in ['LS','NORM','IP']:
                    u=score(g,y['answers'][group+'_'+k],q['qids'])['U']
                    means.append(dict(model=t,j=j,group=group,k=k,U=u))
                w=y['a']['layouts'][group]['answers'];z=e['results']['1.25']['layouts'][group]['answers']
                for ix in '01':
                    for alg,rec in [('split',w),('shift',w),('residual',z),('nshift',z)]:
                        off=first_fork(rec['native'+ix],rec[alg+2*ix])['turn']!='none'
                        errors.append(dict(model=t,j=j,group=group,k=ix,method=alg,fork=int(off)))
    df=pd.DataFrame(means);ef=pd.DataFrame(errors)
    df.to_csv(d/'figure1_U.csv',index=False);ef.to_csv(d/'figure1_forks.csv',index=False)
    ax.set_title('A   四模型同页平均',loc='left',pad=11,color=navy)
    for i,(gr,c,label)in enumerate([('J',navy,'原分配 J'),('F',teal,'全局 K 下限 F')]):
        vals=df[df.group==gr].groupby('k').U.mean().loc[['LS','NORM','IP']].values
        xx=np.arange(3)+.185*(2*i-1);ax.bar(xx,vals,width=.35,color=c,label=label)
        for k,v in zip(xx,vals):ax.text(k,v+1,f'{v:.1f}',ha='center',fontsize=8,color=c)
    ax.set(ylim=[0,103],xticks=range(3),xticklabels=['LS','NORM','IP']);ax.legend(ncol=2,frameon=False,fontsize=9,loc='upper left')
    ay.set_title('B   生成序列分叉次数',loc='left',pad=11,color=navy)
    tab=ef.groupby(['method','model']).fork.sum()
    for i,(method,label,c)in enumerate([('split','显式混合',brown),('shift','显式平移',violet),('residual','单条差值',navy),('nshift','单条平移',teal)]):
        y=tab.loc[method].loc[tags].values;xx=np.arange(4)+(i-1.5)*.19
        ay.bar(xx,y,.17,color=c,label=label)
        for k,v in zip(xx,y):ay.text(k,v+.13,str(int(v)),fontsize=8,color=c,ha='center')
    ay.set(xticks=range(4),xticklabels=labs,ylim=(0,1.39*max(tab)+.5));ay.legend(ncol=4,frameon=False,fontsize=8.4,loc='upper left',columnspacing=.9,handlelength=1.1)
    saveit(fig,'figure1')
    fig,(ax,ay,az)=base('策略差、尖锐度与编码器边界','左图为两款 Gemma 4 的单条四格。中图用 CAL12 固定分组，右图为 RTN 的实际分区偏移。图中 KL 和偏移均使用自然对数。','两种机制实现不混算。中图高减低的 LS 偏移越小，越符合衰减预期。右图每层、每头与页等权，正值表示图像分区相对文本膨胀。',[1.12,1.,1.05],3)
    st=rd(d/'native/stats.json')['stats']['1.25']['DEV']['BE']['by_metric']['U']
    ax.set_title('A   策略差 F − J（U）',loc='left',pad=11,color=navy)
    for i,(m,label,c)in enumerate([('residual','差值重组',teal),('nshift','分数平移',brown)]):
        y=np.array([[st[m]['D'+k][v]for v in ['mean','lo','hi']]for k in ('00','10','01','11')]);xx=np.arange(4)+(-.085 if i==0 else .085)
        ax.errorbar(xx,y[:,0],yerr=[y[:,0]-y[:,1],y[:,2]-y[:,0]],fmt='o',color=c,capsize=3,label=label)
    ax.set(xticks=range(4),xticklabels=['00','10','01','11']);ax.axhline(0,c=gray,lw=.7);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,fontsize=8)
    geo=pd.read_csv('measurements/geometry/sharp_test.csv')
    z=geo.query("rate==1.25 and subset=='DEV' and rule=='LS'").set_index('model').loc[tags]
    ay.set_title('B   LS 偏移，高尖锐组减低组',loc='left',pad=11,color=navy,fontsize=11)
    ay.bar(range(4),z['diff'],color=navy,width=.65)
    ay.set(xticks=range(4),xticklabels=[v+'\n'+str(int(k))+' 页'for v,k in zip(labs,z.pages_high)]);ay.tick_params(axis='x',labelsize=8)
    az.set_title('C   RTN 分区偏移',loc='left',pad=11,color=navy)
    data=pd.read_csv(d/'rtn/pooled.csv')
    for t,mm,col in [('B','o',teal),('M','s',brown)]:
        u=data[data.tag==t];az.plot(u.bit,u.delta,marker=mm,color=col,label=t+' 原始')
        az.plot(u.bit,u.shifted,marker=mm,color=col,ls='--',label=t+' 平移')
    az.axhline(0,color=gray,lw=.7);az.set(xticks=range(1,6),xticklabels=[str(i)+' 位'for i in range(1,6)])
    az.legend(fontsize=8,ncol=2,frameon=False)
    saveit(fig,'figure2')