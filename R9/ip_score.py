from recheck import *
def compute(d):
    d=Path(d);d.mkdir()
    names=c.read(S/'IPWrite'/'env.json')['arms']
    for j in ['IPRead','IPFix']:assert c.read(S/j/'env.json')['source']==c.digest(S/'IPWrite'/'env.json')
    samples=[];summ=[];effects=[];attention=[]
    for cap,pol in names.items():
        store={k:[]for k in pol}
        for j,ix in enumerate(c.SPLIT['side']):
            a,f,r=[row(x,j) for x in ['IPWrite','IPFix','IPRead']]
            assert a['src']==f['src']==r['src']==c.SPLIT['parents'][str(ix)]['sha']
            assert a['index']==f['index']==r['index']==ix and r['qids']==c.SPLIT['parents'][str(ix)]['ids']
            assert a['files'][cap+'_ls']==a['files'][cap+'_replay']
            if cap=='54':
                h=row('HoldRead',j)
                for n in ['ls','floor']:
                    key=cap+'_'+n
                    assert a['files'][key]==h['storage'][c.identity(pol[n][0])]
                    assert all(r['checks'][key][k]==h['checks'][c.identity(pol[n][0])][k]for k in ['first','own'])
            for name in pol:
                k=cap+'_'+name
                assert a['files'][k]['bytes']==a['files'][cap+'_ls']['bytes']
                batch=quality(r['qids'],r['answers'][k])
                one=quality(r['qids'],r['checks'][k])if k in r['checks']else [None,None]
                t=[v['raw'][k]for v in f['turns']]
                z=dict(cap=cap,name=name,page=ix,bytes=a['files'][k]['bytes'],batch=min(batch),
                    first=batch[0],second=batch[1],solo=one[0]if one[0]is None else min(one),KL=np.mean([u['kl']for u in t]))
                samples.append(z);store[name].append(z)
                stats=np.array([u['att']for u in t]).mean(0)
                for ix2,layer in enumerate([4,9,14,19,24,29,34]):
                    vals=stats[ix2]
                    attention.append(dict(name=name,cap=cap,page=ix,layer=layer,alpha=vals[0],mass=vals[1],weighted=vals[2],intra=vals[3],
                       top=vals[4],logz=vals[5],total=vals[1]+vals[2]))
        for k in store:
            vals={n:values(store,k,n).mean()for n in ('bytes','batch','KL','first','second')}
            if store[k][0]['solo']is not None:vals['solo']=values(store,k,'solo').mean()
            summ.append(dict(name=k,cap=cap,**vals))
        for field in ['solo','batch','KL']:
            a,b,u,v=[values(store,k,field)for k in ('ls','ip','floor','both')]
            # positive denotes benefit. Interaction estimates how much floor helps LESS after correcting the gain.
            pairs={'ip-base':b-a,'floor-base':u-a,'ip_on_floor':v-u,'floor_on_ip':v-b,'substitution':(u-a)-(v-b)}
            if field!='solo':
                pairs.update({k+'-ls':values(store,k,field)-a for k in pol if k not in ['ls','ip','floor','both']})
                pairs['ip-replay']=b-values(store,'replay',field)
            for k,x in pairs.items():
                x=x if field!='KL'else -x
                effects.append(dict(cap=cap,field=field,key=k,**paired(x,'improve',4)))
    for k,v in zip(['rows','cells','effects','attention'],[samples,summ,effects,attention]):write(d,k,v)
if __name__=='__main__':compute(sys.argv[1])