"""Track the blind and no-history references from the same VisDial 64 images."""
from evaluate8 import *
def score(tag):
    name='Extra'+tag;z=read(name);h=z['env'];v=h['prior'];base=read('Nat'+tag)
    assert h['script']==digest(P/'nat_transfer.py') and h['train']==read('Dev'+tag)['attestation']['env']and h['low']==read('Low'+tag)['attestation']['env']
    for f,s in h['deps'].items():assert digest(P/('Natural'if f.startswith('natural')and f!='natural_base.py'else '')/f)==s
    assert len(z['items'])==64
    frame=[]
    for j,(a,b)in enumerate(zip(z['items'],base['items'])):
        assert a['src']==b['src']and a['index']==j and a['qid']==b['qid']
        for mode,y in a['answers'].items():
            assert y['qcredit']==y['dup']and a['repeat']
            row=dict(tag=tag,index=j,image=a['src'],mode=mode,qid=a['qid'])
            for k,s in y.items():row[k]=100*sn.score_id(a['qid'],s['text'])
            row['blind']=100*sn.score_id(a['qid'],b['output']['blind']['text'])
            row['match']=int(b['output'][mode]['full']==y['full'])
            frame.append(row)
    t=pd.DataFrame(frame);t.to_csv(R/(name+'_scores.csv'),index=False)
    out=[]
    for label,g in t.groupby('mode'):
        r=dict(tag=tag,mode=label,n=len(g),**g.select_dtypes(include='number').mean().to_dict())
        for a,b in [('qcredit','cal'),('qcredit','u33')if 'u33'in g else ('qcredit','qu33'),('fisher','u22'),('fisher','joint_rate'),('fisher','lowcal'),('full','blind')]:
            tab(r,a+'-'+b,(g[a]-g[b]).values,4)
        print(tag,label,{k:round(r[k],1)for k in ['full','cal','qu33','qcredit','lowcal','u22','fisher','joint_rate','blind']})
        out.append(r)
    put(name+'_summary',dict(rows=out))
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag)
    pool('Extra','extra')