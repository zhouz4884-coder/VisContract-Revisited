"""Identical dispatch boundaries. Source document is the independent unit, not trials, arms, or turns."""
from evaluate8 import *
from score_dialog import score_id
def run():
    a=read('TinyWrite');b=read('TinyRead');p=read('PJBuildB');old=read('PJReadB')
    assert len(a['items'])==len(b['items'])==24
    assert a['env']['script']==b['env']['script']==digest(P/'bench2.py')
    assert a['env']['source']==read('LowB')['attestation']['env']and b['env']['source']==a['attestation']['env']
    assert b['env']['camera']==p['attestation']['env']
    assert b['env']['params']==old['env']['reader_parameters']
    rows=[];diff=[]
    for j,(s,t,z)in enumerate(zip(a['items'],b['items'],p['items'])):
        assert s['src']==t['src']==z['src'] and s['N']==z['N']
        for k,d in t['records'].items():
            req=z if k=='projection'else s['records'][k]
            assert req['sha']==d['sha']and req['bytes']==d['bytes']
            for rep,trial in enumerate(d['trials']):
                for tx,u in enumerate(trial):
                    assert u['qid']==z['qids'][tx]
                    assert u['y']==d['trials'][0][tx]['y']and u['first_sha']==d['trials'][0][tx]['first_sha']
                    ref=t['records']['projection']['trials'][0][tx]
                    if k=='projection':assert u['y']==old['items'][j]['trials'][0][tx]['y']
                    rows.append(dict(index=j,image=s['src'],mode=k,rep=rep,turn=tx+1,bytes=d['bytes'],score=100*score_id(u['qid'],u['y']['text']),
                         first_ms=u['first_ms'],total_ms=u['total_ms'],peak_mib=u['peak']/2**20,disk=u['disk_ms'],resident=u['resident'],
                         same=int(u['y']==ref['y']),steps=u['steps']))
    a=pd.DataFrame(rows);assert len(a)==384
    a.to_csv(R/'tiny_times.csv',index=False)
    fields=['bytes','score','first_ms','total_ms','peak_mib','disk','resident','same','steps']
    q=a.groupby(['index','turn','mode'])[fields].median().reset_index();h=q.groupby('mode')[fields].median()
    for k in ['bytes','score','same']:h['avg_'+k]=q.groupby('mode')[k].mean()
    h.to_csv(R/'tiny_costs.csv')
    print(h[['avg_bytes','first_ms','total_ms','peak_mib','avg_score','avg_same']].round(3).to_string())
    for k in ['fisher','joint_rate','u22']:
        u=dict(mode=k)
        for v in ['bytes','score','first_ms','total_ms','peak_mib']:
            r=q.pivot(index=['index','turn'],columns='mode',values=v);dz=(r[k]-r.projection).groupby(level=0).mean()
            tab(u,v,dz.values,3)
        diff.append(u)
    pd.DataFrame(diff).to_csv(R/'tiny_diff.csv',index=False)
if __name__=='__main__':run()