from recheck import *
import pandas as pd
def run(dest,tags='BENM'):
    d=Path(dest);d.mkdir();rows=[];out=[]
    for tag in tags:
        job='Const'+tag;f='Cross'+tag
        assert c.read(S/job/'env.json')['origin']==c.digest(S/f/'env.json')
        for j,ix in enumerate(c.SPLIT['side']):
            r=row(job,j);old=row(f,j)
            assert r['index']==ix==old['index']and r['src']==old['src']and r['qids']==old['qids']and r['hist']==old['hist']
            for k,t in r['inputs'].items():
                assert all(t[i]==old['files'][t['source']][i]for i in ['sha','bytes'])
                z=r['answers'][k];y=quality(r['qids'],z);prev=old['answers'].get(k)
                if prev:assert abs(np.mean(z['kl'])-np.mean(prev['kl']))<1.e-8
                rows.append(dict(model=tag,key=k,page=ix,U=min(y),KL=np.mean(z['kl']),q1=y[0],q2=y[1],
                              old_diff=min(y)-min(quality(r['qids'],prev))if prev else None))
    vals=pd.DataFrame(rows)
    for models,label in [([t],t)for t in tags]+[(list(tags),'all')]:
        df=vals[vals.model.isin(models)]
        for field in ['U','KL']:
            v=df.pivot_table(index='page',columns='key',values=field)*(-1 if field=='KL'else 1)
            dif={p:v['2_'+p]-v['1_'+p]for p in ('ls','const','first','only','unit','norm')}
            effects={'contribution_'+n:dif['ls']-dif[n] for n in dif if n!='ls'}
            effects.update({n+'_gain1':v['1_'+n]-v['1_ls']for n in ('const','only','norm','unit')})
            effects.update(specific=dif['const']-dif['only'],one=v['1_only']-v['1_const'],two=v['2_only']-v['2_const'])
            for k,x in effects.items():out.append(dict(group=label,field=field,test=k,**paired(x.values,'mean',4)))
    write(d,'rows',rows);write(d,'effects',out)
    v=vals.pivot_table(index='page',columns='key',values='U')
    drop=(v['2_ls']-v['1_ls'])-(v['2_const']-v['1_const'])
    write(d,'plan_power',power(drop.values,'P_const',K=1,delta=5))
    vals.groupby(['model','key'])[['U','KL']].mean().to_csv(d/'cells.csv')
if __name__=='__main__':run(*sys.argv[1:])