"""Authoritative solo replays. No answers in the emitter or in the replay host inputs."""
from score_position import *
sys.path.insert(0,str(P/'Doc_new'))
from score_new import score_id
def evaluate(tag):
    w,e=prepare('Build'+tag);h=w['env'];v=h['prior']
    b=read('Check'+tag)
    lock=json.loads((P/'physical_lock.json').read_bytes())
    assert digest(P/'physical_lock.json')=='697b2b387b6f8214a3f5353ca92daa52af92f4b99e34260f4e98f7941cdbd4e3'
    for n,s in lock.items():assert digest(P/n)==s
    assert h['physical']==b['env']['physical']==digest(P/'physical.py')and h['script']==digest(P/'visual.py')
    assert h['engine']==b['env']['engine']and b['env']['build']==w['attestation']['env']and 'vision_tower'in b['env']['removed']
    for k,x in h['data'].items():assert x==digest(P/'Doc_new'/k)
    ids=json.loads((P/'Doc_new/doc_new96.json').read_bytes())
    assert len(w['items'])==len(b['items'])==len(ids)==96
    excluded={q['src']for q in e['cal']+read('Pos'+tag)['items']}
    price=v['price'];head=4*(10+v['n']+len(price)*3)
    out=[]
    for i,(raw,row,src) in enumerate(zip(w['items'],b['items'],ids)):
        key=raw['qid'];assert row['qid']==key==src['qs'][0]['id']and raw['question']==row['question']and row['duplicate']
        assert raw['src']==src['sha']and raw['src']not in excluded
        data=raw['inputs'];n=data['n'];s=data['first'];assert data['end']==n+s and data['length']+24<v['window']
        cap=audit(raw,v,e['policy']['measures'],True)
        assert set(row['solo'])=={'div_flat','div_last'}and len(raw['storage'])==len(row['batch'])==13
        d=dict(tag=tag,task='doc',index=i,qid=key,image=raw['src'],N=n,m=data['m'],suffix=data['length']-data['end'],
              full_bytes=(n+s)*sum(price),vision_full=n*sum(price),vision=cap,total=cap+head+s*sum(price),header=head,
              full=100*score_id(key,raw['sim']['full']['text']))
        if raw['native']:d['native']=int(raw['native']==raw['sim']['full'])
        for k,item in raw['storage'].items():
            mode,layout,log=raw['opts'][k];counts=raw['rows'][layout]
            fee=sum(a*c for a,c in zip(price,counts))
            assert fee==item['charged']and item['bytes']==head+s*sum(price)+fee
            assert row['storage'][k]==dict(bytes=item['bytes'],sha=item['sha'])
            u=row['batch'][k]
            d[k]=100*score_id(key,u['text']);d['cut_'+k]=int(not u['eos']);d['sim_'+k]=int(u==raw['sim'][k])
            if k in row['solo']:
                z=row['solo'][k];d['solo_'+k]=100*score_id(key,z['text'])
                d['cut_solo_'+k]=int(not z['eos']);d['equal_'+k]=int(z==u)
        out.append(d)
    f=pd.DataFrame(out);assert f.image.is_unique and f.qid.is_unique
    f.to_csv(R/('File'+tag+'_scores.csv'),index=False)
    primary='solo_div_last';base='solo_div_flat'
    result=dict(tag=tag,n=len(f),full=float(f.full.mean()),native=int(f.native.sum()),checked=int(f.native.count()),
      pct=100*f.total.sum()/f.full_bytes.sum(),pct_image=100*f.vision.sum()/f.vision_full.sum(),min_bytes=int(f.total.min()),max_bytes=int(f.total.max()))
    for k in list(raw['storage'])+[primary,base]:
        result[k]=float(f[k].mean());result['cut_'+k]=int(f['cut_'+k].sum())
        if k in raw['storage']:result['sim_'+k]=int(f['sim_'+k].sum())
    for k in ('div_last','div_flat'):result['equal_'+k]=int(f['equal_'+k].sum())
    pairs=[(primary,base)]+[('div_last','div_'+k)for k in ('flat','equal','prev','back','writer','read','cal')]+[('div_cal','div_writer'),('div_read','div_writer'),('div_cal','div_read'),('div_intact','div_swap'),('det_last','det_flat')]
    for a,c in pairs:
        p=a+'-'+c;gap=f[a]-f[c];tab(result,p,gap.values,4)
        result[p+'_wins']=int((gap>0).sum());result[p+'_losses']=int((gap<0).sum())
        bad=(f['cut_'+a]+f['cut_'+c])>0
        result[p+'_floor']=float(np.where(bad,-100,gap).mean())
        result[p+'_no33']=float(gap[f.suffix!=33].mean())
    put('File'+tag+'_summary',result)
    print(tag,{k:round(result[k],2)for k in ('pct_image','pct','full',base,primary,primary+'-'+base+'_family_lo','div_equal','div_prev','div_back','div_writer','div_read','div_cal','det_flat','det_last','native')})
def combine():
    a=[json.loads(p.read_bytes())for p in sorted(R.glob('File?_summary.json'))]
    if a:pd.DataFrame(a).to_csv(R/'files.csv',index=False)
    if len(a)!=4:return
    x=[pd.read_csv(R/('File'+k+'_scores.csv')).set_index('image')for k in 'NMBE']
    assert all(h.index.equals(x[0].index)and (h.qid==x[0].qid).all()for h in x)
    main={};q=pd.DataFrame(index=x[0].index)
    for k in ('solo_div_last','solo_div_flat','div_last','div_flat','div_equal','div_prev','div_back','div_read','div_writer','div_cal','det_last','det_flat','div_swap','div_intact'):
        q[k]=np.mean([t[k].values for t in x],0);main[k]=float(q[k].mean())
    for a,b in [('solo_div_last','solo_div_flat'),('div_last','div_flat'),('div_last','div_prev'),('div_last','div_equal'),('div_last','div_back'),
                ('div_last','div_cal'),('div_last','div_read'),('div_read','div_writer'),('div_cal','div_writer'),('div_cal','div_read'),('div_intact','div_swap'),('det_last','det_flat')]:
        gap=q[a]-q[b];p=a+'-'+b
        tab(main,p,gap.values,1 if a=='solo_div_last'else 11)
        main[p+'_wins']=int((gap>0).sum());main[p+'_losses']=int((gap<0).sum())
        print(p,*(round(main[p+n],2)for n in ['','_family_lo','_family_hi']))
    q.to_csv(R/'by_page.csv');put('primary',main)
if __name__=='__main__':
    for k in sys.argv[1:]:evaluate(k)
    combine()