"""Time is per request, grouped by source page. Never multiply n by repeats or arms."""
from evaluate8 import *
from score_dialog import score_id
def score():
    p=read('PJBuildB');r=read('PJReadB');q=read('KVBench');a=read('BankB')
    assert len(r['items'])==len(p['items'])==len(q['items'])==24
    assert q['env']['source']==a['attestation']['env']
    assert p['env']['script']==r['env']['script']==q['env']['projection']==digest(P/'Projection/projection.py')
    assert r['env']['core']==q['env']['core']==digest(P/'Projection/project_core.py')
    assert r['env']['reader_parameters']==q['env']['params'] and q['env']['bench']==digest(P/'timed.py')
    assert q['env']['archive']==digest(P/'archive.py')and q['env']['executor']==digest(P/'batch8.py')
    dataset=json.loads((P/'Doc_dialog/dialog96.json').read_bytes())
    obs=[];agrees=[]
    for j,(b,x,y) in enumerate(zip(p['items'],r['items'],q['items'])):
        assert b['src']==x['src']==y['src']==a['items'][j]['src']==dataset[j]['sha']
        assert b['qids']==x['qids']==y['qids']==a['items'][j]['qids']and b['sha']==x['sha']
        for i,c in enumerate(b['checks']):
            pr=x['trials'][0][i]
            agrees.append(dict(index=j,turn=i+1,full_logits=c['first_equal'],full_seq=c['same'],reader_logits=c['first_sha']==pr['first_sha'],
                   reader_vs_native=c['full_own']==pr['y'],reader_sequence=c['projected']==pr['y'],first_kl=c['kl']))
        ref=x['trials'][0]
        for k,t in dict(project=x,**y['records']).items():
            assert len(t['trials'])==2
            if k!='project':
                stat=a['items'][j]['storage'][k]
                assert t['bytes']==stat['bytes'] and t['sha']==stat['sha']
            for rep,trial in enumerate(t['trials']):
                for i,c in enumerate(trial):
                    expected=t['trials'][0][i]
                    assert c['y']==expected['y']and c['first_sha']==expected['first_sha']and c['qid']==y['qids'][i]
                    assert c['first_ms']<=c['total_ms'] and c['steps']>=1
                    d=dict(index=j,image=y['src'],turn=i+1,repeat=rep,mode=k,bytes=t['bytes'],score=100*score_id(c['qid'],c['y']['text']),
                        same_tokens=int(c['y']==ref[i]['y']),same_length=int(c['steps']==ref[i]['steps']),peak_mib=c['peak']/2**20)
                    for cc in ('resident','steps','suffix','length','prompt_ms','disk_ms','first_ms','total_ms','gpu_first_ms','gpu_total_ms'):d[cc]=c[cc]
                    obs.append(d)
    f=pd.DataFrame(obs);v=pd.DataFrame(agrees)
    f.to_csv(R/'timings.csv',index=False);v.to_csv(R/'projection_validation.csv',index=False)
    print(v.select_dtypes('bool').sum().to_dict(),len(v))
    # Median across two repeats first. Summaries over the 48 distinct page-turn requests.
    fields=['first_ms','total_ms','disk_ms','steps','peak_mib','bytes','score','same_tokens','same_length','prompt_ms','resident']
    u=f.groupby(['index','turn','mode'])[fields].median().reset_index();med=u.groupby('mode')[fields].median()
    for field in ['bytes','same_tokens','score','same_length']:med['mean_'+field]=u.groupby('mode')[field].mean()
    med.to_csv(R/'costs.csv')
    print(med[['mean_bytes','first_ms','total_ms','peak_mib','mean_score','mean_same_tokens']].round(3).to_string())
    result=[]
    for k,g in u.groupby('mode'):
        if k=='project':continue
        d={'mode':k}
        for col in ['first_ms','total_ms','peak_mib','score','bytes']:
            x=u.pivot(index=['index','turn'],columns='mode',values=col)
            diff=(x[k]-x.project).groupby(level=0).mean()
            tab(d,col,diff.values,4)
        result.append(d)
    pd.DataFrame(result).to_csv(R/'cost_contrasts.csv',index=False)
if __name__=='__main__':score()