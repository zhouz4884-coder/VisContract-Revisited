"""R13 offline only. Require exact execution receipts, all parents and locked feature inputs."""
from protocol13 import *
import numpy as np,pandas as pd
import stat13,metric12
def assertsealed(phase):
    check()
    lock=read(Z/'predictions.lock.json')
    rc=read(Z/(phase+'.receipt.json'))
    chk(Z/'predictions.lock.json',rc['predictions']);chk(Z/'protocol.lock.json',lock['protocol'])
    chk(Z/'predictors.json',lock['predictors']);chk(Z/'cells.json',lock['cells'])
    tags='BENMQ' if phase=='main' else read(Z/'followup.lock.json')['tags']
    assert set(rc['rows'])==set(tags)
    n=0
    for m in tags:
        for j in range(48):
            r=rc['rows'][m][str(j)];hdr=lock['models'][m]
            path=Z/r['file']
            chk(path,r['sha'])
            arms=hdr['arms'] if phase=='main' else read(Z/'followup.lock.json')['arms']
            v=read(path)
            assert set(v['arms'])==set(arms) and v['j']==j and v['model']==m and v['features']==hdr['features'][str(j)]['sha']
            assert v['archive']['12'][0]==v['archive']['21'][0]
            for a in arms:
                item=v['arms'][a]
                metric12.check_trace(item)
                c=item['checks']
                assert not c.get('invalid',0) and c['vision_bias']==0 and c['positions']>0
                assert c['calls']==1+sum(t['length']for t in item['sequence'])
                if a in ('21','HHH','LLL'):assert all(item['identical'].values())and item['kl_diff']<=1e-8
                n+=1
    assert n==rc['n']
    return rc,lock
def grade_rows(phase,folder):
    rc,lock=assertsealed(phase)
    # Reuse only the R12 receipt that permits its 96 questions. Never read another population.
    grade=metric12.unlock('aabd66628502a0559e3dcf9eac127035961da5b5630f83cdc87af7aa6886db14')
    records=[];reverse=[];dups=[];pairs=[];cost=[];control={};aux={}
    for m,files in rc['rows'].items():
        ml=lock['models'][m];control[m]={}
        accum=collections.defaultdict(list)
        for ji,fi in files.items():
            j=int(ji);row=read(Z/fi['file']);per={}
            fee=row['archive']
            cost.append(dict(model=m,j=j,sec=row['elapsed'],peak=row['peak'],bytes12=fee['12'][0],bytes21=fee['21'][0],bytes22=fee['22'][0]))
            for name,v in row['arms'].items():
                values=grade(j,v);ch=v['checks']
                detail=dict(model=m,j=j,arm=name,**values,KL=float(np.mean(v['kl'])),KL_1=v['kl'][0],KL_2=v['kl'][1],
                        KL64=float(np.mean(v['kl64'])),positions=ch['positions'],changed=ch.get('changed',0),calls=ch['calls'],
                        elapsed=v['sec'],tie_cast=ch.get('tie_cast',0),identity=v.get('kl_diff',None))
                records.append(detail);per[name]=detail
                for side in ['both','L','H']:
                    tk=name+'.'+side
                    if tk not in row['ties']:continue
                    rv=row['ties'][tk]['rec']
                    u=grade(j,rv)
                    reverse.append(dict(side=side,model=m,j=j,arm=name,change=u['U']-values['U'],change_KL=np.mean(rv['kl'])-detail['KL'],
                                         changed_tokens=int(not row['ties'][tk]['eq']['sequence']),sec=rv['sec']))
                if name in row['dups']:
                    rep=row['dups'][name];same=all(rep['eq'].values())
                    dif=0 if same else grade(j,rep['rec'])['U']-values['U']
                    dups.append(dict(model=m,j=j,arm=name,identity=same,change=dif,abs_logits=rep['abs_logits'],sec=rep['sec']))
                for k in ['ray','Qbounds','random']:
                    if k in ch:accum[name+'.'+k].append(ch[k])
            for pair,co in row['pairs'].items():
                for i,v in enumerate(co['terms']):
                    a=co['fork'][i]
                    pairs.append(dict(model=m,j=j,pair=pair,turn=i+1,gain=v[0],alignment=v[1],movement=v[2],error=v[3],changed=int(not a['equal']),position=a['pos'],same_input=a['same_input']))
            if phase=='main':
                for end in 'LH':
                    options=[end+end+'I'] if ml['control_inverse'][end]else [end+'R'+str(i)for i in (1301,1302,1303)]
                    records.append(dict(model=m,j=j,arm='C'+end,**{k:float(np.mean([per[a][k]for a in options]))for k in stat13.METRICS}))
        aux[m]={k:np.sum(a,axis=0).tolist() for k,a in accum.items()}
        if phase=='main':
            for end in 'LH':
                if ml['control_inverse'][end]:
                    control[m][end]=bool(ml['control_dev'][end]['pass'])
                else:
                    coverage=[]
                    for i in (1301,1302,1303):
                        z=aux[m][end+'R'+str(i)+'.random']
                        coverage.append(z[1]/z[0] if z[0]>0 else 0.)
                    control[m][end]=bool(min(coverage)>=.90)
                    aux[m][end+'.coverage']=coverage
    folder.mkdir()
    for name,lst in [('arm_data',records),('tie_reversal',reverse),('gather_replay',dups),('kl_and_forks',pairs),('timing',cost)]:
        (pd.DataFrame(lst) if lst else pd.DataFrame(columns=['model','j','arm','change'])).to_csv(folder/(name+'.csv'),index=False)
    seal(folder/'numerics.json',dict(controls=control,aggregates=aux,receipt=grade.receipt))
    return pd.DataFrame(records),dups,reverse,control

def main(target='stats'):
    folder=Z/target
    rows,dups,rev,controls=grade_rows('main',folder)
    assert len(dups)==80
    df=rows[~rows.arm.str.match('^[LH]R[0-9]')].copy()
    feat=pd.DataFrame(read(Z/'predictors.json'))
    feat.to_csv(folder/'predictors.csv',index=False)
    technical=not any(r['change'] for r in dups)
    sense={}
    for side in ['both','L','H']:
        alt=df.copy()
        lock=read(Z/'predictions.lock.json')
        for t in rev:
            a=t['arm'];m=t['model'];names=[a]
            # LLH can only change under H-order ties; HHL only under L-order ties.
            if t['side']!=side and not(t['side']=='both' and (a,side) in [('LLH','H'),('HHL','L')]):continue
            if a in ('LLI','HHI') and lock['models'][m]['control_inverse'][a[0]]:names.append('C'+a[0])
            selected=(alt.model==m)&(alt.j==t['j'])&alt.arm.isin(names)
            alt.loc[selected,'U']+=t['change']
        effects={}
        for fam,members in st.GROUPS.items():
            compares=[]
            for dataset in (df,alt):
                y=dataset[dataset.model.isin(members)].groupby(['j','arm']).U.mean().unstack().sort_index()
                compares.append(st.task_contrasts({a:v.to_numpy()for a,v in y.items()})[0])
            effects[fam]=compares
        for fam in ('FA','FM'):
            table=[st.family({p+'.'+k:v for p in effects for k,v in effects[p][i][fam].items()})['rows'] for i in (0,1)]
            for p,members in st.GROUPS.items():
                for k in (['g_L','g_H','LLH-CL'] if fam=='FA' else ['22-CH']):
                    key=p+'.'+k;v,w=table[0][key],table[1][key]
                    flags=lambda row:[row['mean']>0,row['dev2']>=0,row['dev1']>=0,st.significant(row),st.significant(row,'lo',2.)]
                    sensitive=flags(v)!=flags(w) or abs(v['mean']-w['mean'])>=2
                    if sensitive:
                        for m in members:
                            controls[m]['H' if k in ('g_H','22-CH') else 'L']=False
                            if k=='g_H':controls[m]['L']=False # g_H necessary for bidirectional main claim
                    sense[side+'.'+key]=dict(sensitive=sensitive,delta=w['mean']-v['mean'],before=flags(v),after=flags(w))
    seal(folder/'sensitivity.json',sense)
    v=stat13.run(df,feat,controls,folder/'results',technical=technical)
    f=v['followup']
    print('technical',technical,'reverse',len(rev),'gather',len(dups),'followup',f)
    if f['action'] in ('EQUAL_LENGTH','DONOR_FREE'):
        extra=dict(utc=now(),table=info(folder/'arm_data.csv'),decision=info(folder/'results/verdict.json'),technique=f.get('technique','length'),
                   tags=[m for p in f['groups'] for m in st.GROUPS[p]],arms=['Pr','Xr']if f['action']=='EQUAL_LENGTH'else['D12','D21'],groups=f['groups'])
        seal(Z/'followup.lock.json',extra)
def extra(target='stats'):
    f=read(Z/'followup.lock.json')
    chk(Z/f['decision']['file'],f['decision']['sha'])
    folder=Z/target;d=folder/'extra'
    more,dups,rev,controls=grade_rows('extra',d)
    chk(Z/f['table']['file'],f['table']['sha'])
    old=pd.read_csv(folder/'arm_data.csv',dtype={'arm':str},float_precision='round_trip')
    df=pd.concat([old,more],ignore_index=True)
    if f['technique']=='length':stat13.equal_length(df,f['groups'],d/'results')
    else:stat13.donor_free(df,f['technique'],d/'results')
if __name__=='__main__':{'main':main,'extra':extra}[sys.argv[1]](*sys.argv[2:])
