"""Independent document = one statistical unit. Score only generated answers on the workstation."""
from evaluate8 import *
import score_dialog as sd
import bits,position_plan as pp
from tight_plan import solve
def score(tag):
    w=read('Bank'+tag);a=read('Talk'+tag);h=w['env'];z=a['env']
    assert h['script']==z['script']==digest(P/'archive.py')and a['env']['origin']==w['attestation']['env']
    assert z['engine']==h['engine']==digest(P/'engine4.py')and 'vision_tower'in z['removed']
    assert digest(P/'confirm_lock.json')=='859663f84712db00ae41d30791dc20402d14e6735180d65cf527810518afe39f'
    for f,sha in json.loads((P/'confirm_lock.json').read_bytes()).items():assert digest(P/f)==sha
    for n,u in h['inputs'].items():assert digest((P/'Doc_dialog' if n.startswith('dialog96')else P)/n)==u
    assert z['questions']==digest(P/'Doc_dialog'/'dialog96.json')
    meta=json.loads((P/'Doc_dialog'/'dialog96.json').read_bytes());v=h['prior'];price=v['price'];src=len(price)
    head=4*(8+v['n']+5*src)
    p=ref(tag);dev=read('Dev'+tag)
    assert h['dev']==dev['attestation']['env']and v==p['env']['prior']
    cal=dev['env']['fit'];layouts=bits.assign(v,p['env'],cal['cal'])
    assert layouts==cal['layouts']
    excluded=set([r['src']for r in p['env']['cal']]+[r['src']for r in p['items']])
    assert len(meta)==len(a['items'])==len(w['items'])==96
    rows=[];costs=[];val=[]
    for i,(q,b,r)in enumerate(zip(meta,w['items'],a['items'])):
        assert q['sha']==b['src']==r['src']and q['sha']not in excluded
        keys=b['qids'];assert keys==r['qids']==[t['id']for t in q['qs']]and len(set(keys))==2
        assert b['index']==r['index']==i and r['repeat']
        n=b['N'];s=b['s'];cost=price;H=v['heads'];common=sum(cost)*s+head
        plans,cap=pp.layouts(v,p['env']['policy']['measures'],n);unit=min(cost)
        plans['read']=solve(p['env']['policy']['measures']['read'],[c//unit for c in price],(n+15)//16,n,cap//unit)
        plans['full']=[n]*src
        assert sorted(b['order'])==list(range(n))and len(b['storage'])==len(r['storage'])==15
        assert r['answers']['repeat']==r['answers']['qcredit']
        for k,x in b['storage'].items():
            if k.startswith('q'):
                assert b['config'][k]==[[n,t,u]for t,u in layouts[k[1:]]]
                charge=3*n*sum(price)//16 + sum(price)+4*n*H*src
            else:
                assert b['config'][k]==[[j,16,16]for j in plans[k]]
                charge=sum(price)*n if k=='full'else cap
            assert x['bytes']==charge+common and x['charge']==charge
            assert r['storage'][k]==dict(bytes=x['bytes'],sha=x['sha'])
            costs.append(dict(tag=tag,index=i,image=q['sha'],name=k,bytes=x['bytes'],charged=charge,common=common,dense=sum(price)*(s+n),vision=sum(price)*n))
            t=r['answers'][k];result={}
            for j,key in [('first',keys[0]),('reset',keys[1]),('own',keys[1]),('fixed',keys[1])]:
                y=t[j]['y'];assert t[j]['length']+s+n+24<v['window']
                result[j]=100*sd.score_id(key,y['text']);result['cut_'+j]=int(not y['eos'])
            result['u']=min(result['first'],result['own']);result['both']=100*int(result['u']==100)
            result['joint_mean']=.5*(result['first']+result['own'])
            result['u_reset']=min(result['first'],result['reset'])
            result['history']=result['own']-result['reset']
            result['own_fixed']=result['own']-result['fixed']
            result['same_first_seq']=int(t['first']['y']==r['answers']['full']['first']['y'])
            result['same_first']=int(t['first']['y']['text']==r['answers']['full']['first']['y']['text'])
            result['u_fixed']=min(result['first'],result['fixed'])
            result['same_second']=int(t['own']['y']==t['fixed']['y'])
            if k=='full':assert t['own']['length']==t['fixed']['length']
            rows.append(dict(tag=tag,index=i,image=q['sha'],qid1=keys[0],qid2=keys[1],name=k,**result))
        assert b['storage']['qcredit']['bytes']<=b['storage']['cal']['bytes']
        if not i%12:
            for k,t in dict(r['solo'],native=b['native']).items():
                origin=r['answers']['full'if k=='native'else k]
                for j,a0 in enumerate(t):
                    refa=origin['first'if j==0 else 'own']['y']
                    val.append(dict(tag=tag,index=i,arm=k,turn=j+1,identical=int(refa==a0),score_diff=100*(sd.score_id(keys[j],a0['text'])-sd.score_id(keys[j],refa['text']))))
    f=pd.DataFrame(rows);c=pd.DataFrame(costs);check=pd.DataFrame(val)
    assert len(f)==len(c)==96*15 and f.image.nunique()==96 and len(check)==80
    for j,g in [('scores',f),('costs',c),('checks',check)]:g.to_csv(R/('Talk'+tag+'_'+j+'.csv'),index=False)
    print(tag,f.groupby('name')[['first','own','reset','u','both']].mean().round(2).to_string())
def pool8(tags):
    frames={}
    for part in ('scores','costs','checks'):
        frames[part]=pd.concat([pd.read_csv(R/('Talk'+k+'_'+part+'.csv'))for k in tags],ignore_index=True)
    t=frames['scores'];c=frames['costs']
    assert t.groupby('image').size().eq(len(tags)*15).all()
    cc=c.groupby(['tag','name'])[['bytes','charged','common','dense','vision']].sum()
    cc['pct']=100*cc.bytes/cc.dense;cc['image_pct']=100*cc.charged/cc.vision;cc['mean_bytes']=cc.bytes/96
    cc.to_csv(R/'talk_price.csv');frames['checks'].to_csv(R/'talk_checks.csv',index=False)
    cols='first own reset fixed u both joint_mean u_reset u_fixed history own_fixed same_first same_first_seq same_second'.split()
    t.groupby(['tag','name'])[cols].mean().to_csv(R/'talk_models.csv')
    agg=t.groupby(['index','name'])[cols].mean().reset_index();agg.groupby('name')[cols].mean().to_csv(R/'talk_panel.csv')
    reports=[]
    for tag,g in [('all',agg)]+list(t.groupby('tag')):
        for metric in ['u','first','own','reset','fixed','both','u_reset','history','own_fixed']:
            table=g.pivot(index='index',columns='name',values=metric)
            for x,y in [('qcredit',k)for k in ('cal','qu33','qjoint_rate','qread','qwriter','qu42','qu24','qraw','qprior','full','last','read','back') if k in table]+[('qu33','cal'),('read','cal'),('last','cal'),('last','flat'),('qjoint_rate','qu33')]:
                vec=(table[x]-table[y]).values
                d=dict(tag=tag,a=x,b=y,metric=metric,n=len(vec),wins=int((vec>0).sum()),losses=int((vec<0).sum()))
                family=2 if tag=='all' and x=='qcredit'and y in ('cal','qu33') and metric=='u'else (8 if x=='qcredit'and y in ('cal','qu33')and metric=='u'else 1)
                tab(d,'diff',vec,family);d['adjust']=family;reports.append(d)
    w=pd.DataFrame(reports);w.to_csv(R/'talk_intervals.csv',index=False)
    print(w[(w.tag=='all')&(w.metric=='u')][['a','b','diff','diff_family_lo','diff_family_hi','wins','losses']].round(3).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[1:]:score(k)
    if all((R/('Talk'+k+'_scores.csv')).is_file()for k in 'NMBE'):pool8('NMBE')