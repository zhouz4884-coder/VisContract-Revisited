from recheck import *
def compute(out):
    d=Path(out);d.mkdir(exist_ok=False)
    notes=[];calls=[];pairs=[]
    for high,low,count in [('32','Dev',4),('Float','Side',24)]:
        if not (S/('TV'+high)/'lock.json').exists():continue
        for k in ('N','X'):
            rows=[]
            for j in range(count):
                a,b=(row('TV'+c,j)for c in (low,high))
                assert a['id']==b['id']and a['src']==b['src']
                for it,(t,p)in enumerate(zip(a['turns'],b['turns'])):
                    assert t['history']==p['history']
                    rows.append((t[k],p[k]))
            comparison=[]
            for pos,dt in enumerate(('bf16','fp32')):
                data=[r[pos]for r in rows]
                inputs=dict(subset=high,table=k,dtype=dt,N=count)
                for pred in data[0]['pred']:
                    diff=[p['vjp_change'][pred]for p in data]
                    shifts=sum(int((u['pred'][pred]+u['CG']<0)!=(u['repeated_vjp'][pred]+u['CG']<0))for u in data)
                    calls.append(dict(**inputs,key=pred,max_change=max(diff),mean_change=np.mean(diff),changed_sign=shifts))
                raw=np.array([q['controls']['raw']['R']for q in data])
                comparison.append(raw)
                cg=np.array([q['CG']for q in data])
                for label in data[0]['compare']:
                    m=[t['compare'][label]['m']for t in data]
                    dot,b2,a2=[np.array([p[y]for p in m])for y in ['dot','p2','t2']]
                    assert (a2>0).all()
                    benefit=2*dot-b2
                    p=benefit.reshape(-1,2).sum(1);den=a2.reshape(-1,2).sum(1)
                    ratio=(p[res(count)].sum(1)/den[res(count)].sum(1))
                    it=np.quantile(ratio,[.025,.975])
                    notes.append(dict(**inputs,arm=label,ratio=p.sum()/den.sum(),lo=it[0],hi=it[1],
                          avgcos=np.mean(dot/np.sqrt(a2*b2).clip(1.e-20)),improved=sum(p>0),med=np.median(p/den),
                          abs_R=np.mean(abs(raw)),norm_target=np.mean(np.sqrt(a2)),norm_predicted=np.mean(np.sqrt(b2)),
                          cg_correct=sum((cg<0)==(raw+cg<0)),gainH=np.mean(abs(raw)-abs(raw-[u['pred']['all']for u in data]))))
            a,b=comparison
            pairs.append(dict(subset=high,table=k,n=count,mean_abs_shift=np.mean(abs(a-b)),max_shift=max(abs(a-b)),flip=sum((a<0)!=(b<0)),
              sign200=sum(((a<0)!=(b<0)) & (abs(a)>.0002)&(abs(b)>.0002))))
    for f,x in zip(('joint','vjp','shift'),(notes,calls,pairs)):write(d,f,x)
if __name__=='__main__':compute(sys.argv[1])