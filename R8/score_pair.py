"""Check invariance when paired histories share the same sequence and batch shapes."""
from evaluate8 import *
from score_dialog import score_id
def run(tag):
    z=read('Pair'+tag);bank=read('Bank'+tag);orig=read('Talk'+tag);h=z['env']
    assert h['script']==digest(P/'audit_pair.py')and h['bank']==bank['attestation']['env']and h['qa']==orig['attestation']['env']
    assert len(z['items'])==96
    data=[]
    for q,r in zip(z['items'],orig['items']):
        key=q['qids'][1];assert q['src']==r['src']and q['qids']==r['qids']
        for k,t in q['answers'].items():
            g=r['answers'][k];assert t['same_history']==(g['first']['y']['text']==r['answers']['full']['first']['y']['text'])
            if t['same_history']:assert t['own']==t['fixed']
            A=lambda p:100*score_id(key,p['text'])
            d=dict(tag=tag,name=k,index=q['index'],image=q['src'],same_text=int(t['same_history']),
                 old_anomaly=int(t['same_history']and g['own']['y']!=g['fixed']['y']),equal_own=int(t['own']==g['own']['y']),
                 equal_fixed=int(t['fixed']==g['fixed']['y']),first=100*score_id(q['qids'][0],g['first']['y']['text']),
                 old=A(g['own']['y']),own=A(t['own']),fixed=A(t['fixed']),reset=A(g['reset']['y']))
            if 'matched_solo'in t:
                d.update(solo=A(t['matched_solo']),kl=t['first_kl'],maxdiff=t['maxdiff'])
            d['u']=min(d['first'],d['own']);d['old_u']=min(d['first'],d['old'])
            d['history']=d['own']-d['reset'];d['first_effect']=d['own']-d['fixed']
            d['delta']=d['own']-d['old'];data.append(d)
    f=pd.DataFrame(data);f.to_csv(R/('Pair'+tag+'_scores.csv'),index=False)
    print(tag,f.groupby('name')[['old_anomaly','equal_own','equal_fixed','same_text','delta']].sum().round(2).to_string())
def combine():
    q=pd.concat([pd.read_csv(R/('Pair'+k+'_scores.csv'))for k in 'NMBE'])
    f=q.groupby(['image','name'])[['old_u','u','history','first_effect','own','fixed','first','reset']].mean().reset_index()
    assert f.image.nunique()==96
    out=[]
    for name,g in f.groupby('name'):
        d={'name':name}
        for k in ('history','first_effect','old_u','u','own','fixed','first','reset'):tab(d,k,g[k].values,4)
        out.append(d)
    for metric in ['u','old_u']:
        w=f.pivot(index='image',columns='name',values=metric)
        for k in ['cal','qu33']:
            d={'name':'qcredit-'+k+'_'+metric}
            tab(d,'effect',(w.qcredit-w[k]).values,2);out.append(d)
            print(d['name'],d['effect'],d['effect_family_lo'],d['effect_family_hi'])
    pd.DataFrame(out).to_csv(R/'matched.csv',index=False)
    q.to_csv(R/'matched_all.csv',index=False)
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
    if all((R/('Pair'+k+'_scores.csv')).is_file()for k in 'NMBE'):combine()