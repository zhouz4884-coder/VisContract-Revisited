"""Separate single-budget swaps from the two-source mediation diagnostic."""
from recheck import *
def run(d,tags):
    d=Path(d);d.mkdir()
    rows=[];summ=[];pairs=[]
    for tag in tags:
        case='Cross'+tag if tag!='P'else 'Partition9'
        env=c.read(S/case/'env.json')
        if tag=='P':assert env['source']==c.digest(S/'IPWrite/env.json')
        data={}
        for i in range(24):
            x=row(case,i);ix=c.SPLIT['side'][i]
            assert x['index']==ix and x['src']==c.SPLIT['parents'][str(ix)]['sha']and x['qids']==c.SPLIT['parents'][str(ix)]['ids']
            if tag!='P':
                assert all(c.units(env['prior']['price'],p)==env['cap'] for p in env['plans'].values())
                assert set(x['files'])==set(env['plans'])and len(set(z['bytes']for z in x['files'].values()))==1
            for key,z in x['answers'].items():
                scores=quality(x['qids'],z)
                rec=dict(model=tag,k=key,idx=ix,first=scores[0],second=scores[1],U=min(scores),KL=np.mean(z['kl']))
                if tag=='P'and key in ('old','end'):
                    n=row('IPRead',i)['answers']['45_'+('ls'if key=='old'else 'private')]
                    rec.update(prior=min(quality(x['qids'],n)),match=all(n[p]==z[p]for p in ['first','own']))
                rows.append(rec);data.setdefault(key,[]).append(rec)
        for k,v in data.items():
            summ.append(dict(model=tag,k=k,**{p:values(data,k,p).mean()for p in v[0]if p not in ['model','k','idx']}))
        for field in ('U','KL'):
            def w(k):return values(data,k,field)*(-1 if field=='KL'else 1)
            if tag=='P':
                dx={key+'-old':w(key)-w('old')for key in ['end','mass','shape','joint','at4','at9','att4','att9']}
                dx.update({k+'-cc00':w(k)-w('cc00')for k in ('cc10','cc01','cc11')})
                dx.update(joint_error=w('joint')-w('end'),mass_shape=w('mass')-w('shape'),interaction=w('joint')-w('mass')-w('shape')+w('old'))
            else:
                dx={k:w('2_'+k)-w('1_'+k)for k in ('ls','only','all','norm','other')}
                dx.update(withinP=dx['ls']-dx['only'],allP=dx['ls']-dx['all'],ip1=w('1_all')-w('1_ls'),ip2=w('2_all')-w('2_ls'))
            for k,v in dx.items():pairs.append(dict(model=tag,field=field,key=k,**paired(v,k=4)))
    for k,v in zip(('cells','contrasts','scores'),(summ,pairs,rows)):write(d,k,v)
if __name__=='__main__':run(*sys.argv[1:])