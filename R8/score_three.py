"""Do not count a linked subset as an independent sample. The third held question is natural text."""
from evaluate8 import *
from score_dialog import score_id
def score(k):
    name='Three'+k;z=read(name);h=z['env'];prior=read('Talk'+k);bank=read('Bank'+k)
    assert h['bank']==bank['attestation']['env']and h['talk']==prior['attestation']['env']
    assert h['script']==digest(P/'third.py')and h['extra']==digest(P/'Doc_dialog/dialog96.third.json')
    extra=json.loads((P/'Doc_dialog/dialog96.third.json').read_bytes())
    assert len(extra)==len(z['items'])==66;rows=[]
    for n,(b,p)in enumerate(zip(z['items'],extra)):
        i=p['index'];r=prior['items'][i];q=p['qs'][0]['id']
        assert b['index']==n and b['page']==i and b['src']==r['src']==p['sha']and b['qids']==r['qids']+[q]and b['duplicate']
        assert b['max_length']+24<h['prior']['window']
        q1,q2=r['qids'];S=lambda u,a:100*score_id(u,a['text'])
        for a in h['names']:
            f=r['answers'][a];t=b['answers']
            a1=S(q1,f['first']['y']);a2=S(q2,f['own']['y']);a3=S(q,t['third'][a]);ar=S(q,t['reset'][a]);ac=S(q2,t['change_first'][a])
            rows.append(dict(tag=k,page=i,idx=n,image=p['sha'],name=a,first=a1,second=a2,third=a3,u2=min(a1,a2),u3=min(a1,a2,a3),
               all3=100*int(min(a1,a2,a3)==100),three_mean=(a1+a2+a3)/3,third_reset=ar,change_first=ac,order_effect=a2-ac,
               changed_score=int(a2!=ac),changed_sequence=int(t['change_first'][a]!=f['own']['y']),third_history=a3-ar,max_length=b['max_length'],
               cut=int(not t['third'][a]['eos'])))
    f=pd.DataFrame(rows);assert len(f)==66*7
    f.to_csv(R/(name+'_scores.csv'),index=False)
    print(k,f.groupby('name')[['u2','u3','third','all3','order_effect']].mean().round(2).to_string())
def combine():
    f=pd.concat([pd.read_csv(R/('Three'+k+'_scores.csv'))for k in 'NMBE'])
    assert f.groupby('image').size().eq(4*7).all()
    cols='first second third u2 u3 all3 third_reset third_history order_effect changed_score changed_sequence cut'.split()
    panel=f.groupby(['idx','name'])[cols].mean().reset_index()
    panel.groupby('name')[cols].mean().to_csv(R/'third_panel.csv')
    f.groupby(['tag','name'])[cols].mean().to_csv(R/'third_models.csv')
    rows=[]
    for t,x in [('all',panel)]+list(f.groupby('tag')):
        for k in ['u2','u3','all3','third','third_history','order_effect']:
            q=x.pivot(index='idx',columns='name',values=k)
            for name in ['cal','qu33','full','qjoint_rate','qwriter','last']:
                d=dict(tag=t,metric=k,baseline=name)
                tab(d,'diff',(q.qcredit-q[name]).values,6 if t=='all'else 24);rows.append(d)
    pd.DataFrame(rows).to_csv(R/'third_intervals.csv',index=False)
if __name__=='__main__':
    for k in sys.argv[1:]:score(k)
    if all((R/('Three'+k+'_scores.csv')).exists()for k in 'NMBE'):combine()