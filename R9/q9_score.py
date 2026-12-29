"""Local-only. Pass a completed Qwen folder or a packed JSON {env,items}; refs never leave this process."""
from pathlib import Path
import argparse,hashlib,json,statistics,sys,math
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
R8=P.parent/'R8'
sys.path.insert(0,str(R8/'Doc_dialog'))
import score_dialog as doc
def read(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(src):
    if src.is_file():
        b=read(src);env=b['env'];rows=b['items']
        if 'attestation'in b:
            def sha(q):return hashlib.sha256(json.dumps(q,ensure_ascii=False,indent=1).encode('utf8')).hexdigest()
            assert sha(env)==b['attestation']['env'] and b['attestation']['items']==list(map(sha,rows))
    else:
        env=read(src/'env.json');rows=[read(x)for x in sorted(src.glob('i*.json'))]
    return env,rows
def collect(src):
    env,items=load(Path(src));plan=read(P/'split.json')
    assert h(P/'split.json')==env['split'] and plan[env['stage']]==env['indices']==[x['index']for x in items]
    assert not set(plan['smoke'])&set(plan['dev']) and plan['qwen']==plan['dev'][:8]
    assert h(P/'q9_core.py')==env['core'] and h(P/'q9_codec.py')==env['codec']
    assert h(P/'q9_run.py')==env['driver'] and h(R8/'bits.py')==env['bits'] and h(R8/'dialog_io.py')==env['dialog']
    if 'safe_driver'in env:assert h(P/'q9_safe.py')==env['safe_driver']
    assert env['heads']==[28,4,128] and env['controlled']==[[11,15],19,23]
    assert not env['window'] and len(env['arms'])==45
    panel=read(R8/'Doc_dialog/dialog96.json')
    for ext in ('.json','.zip'):assert h(R8/'Doc_dialog'/('dialog96'+ext))==env['inputs'][ext]
    names=[r[0]for r in env['arms']]
    pages=[];diag=[];checks=[];grids=[]
    for item in items:
        ix=item['index'];q=panel[ix];ids=[x['id']for x in q['qs']]
        assert ids==item['qids'] and q['sha']==item['src']
        n=item['n'];r=item['codes'];u=r['tariff'];assert r['verified']==112 and item['cut']-item['s']==n
        unit=4*4*128
        for bits in [2,3]:
            assert u[str(bits)]==2*4*(128*2+2*n+n*128*bits//8)
        assert u['lo']==r['lo']*unit<=u['3']<=u['hi']==r['hi']*unit
        assert u['F']==unit*n and r['code_bytes']==28*(u['3']+u['2'])
        assert all(r['total'][k]==sum(u[i]for i in row)for k,row in env['layouts'].items())
        assert sorted(r['order'])==list(range(n))
        base=dict(index=ix,src=q['sha'],n=n)
        assert len(set(ids))==2 and set(item['own'])==set(names)
        assert sorted(k for g in item['groups']for k in g['keys'])==sorted(names)
        for g in item['groups']:
            text={item['first']['answers'][k]['text'] for k in g['keys']};assert len(text)==1
            assert g['same']==(next(iter(text))==item['first']['answers']['full']['text'])
            if g['same']:
                assert g['history_sha']==item['second']['history_sha'] and all(item['own'][k]==item['second']['answers'][k]for k in g['keys'])
        for k,layout,op,donor in env['arms']:
            def value(x,s):return 100*doc.score_id(ids[x],s['text'])
            a=item['first']['answers'][k];b=item['second']['answers'][k];v=item['own'][k]
            s,t,o=value(0,a),value(1,b),value(1,v)
            pages.append(dict(**base,arm=k,layout=layout,mode=op,donor=donor,first=s,common=t,own=o,U=min(s,o),
                both=100*int(s==100 and o==100),U_common=min(s,t),bytes_visual=r['total'][layout],
                aid_bytes=0 if op=='natural' else None,trunc=int(not(a['eos']and v['eos']))))
        for turn in ('first','second'):
            z=item[turn];d=z['diagnostic'];a=z['answers']
            assert a['full']==a['dup'] and a['u33']==a['u33_self']==a['u33_noop']
            assert z['trace']['qhash']['u33']==z['trace']['qhash']['after']
            for name in names:
                v=z['trace']['head'][name]
                assert math.isclose(v['D']+v['Q']+v['cross'],v['T'],abs_tol=1.e-4,rel_tol=2.e-5)
                diag.append(dict(**base,turn=turn,arm=name,kl=d['loss'][name],top=d['top'][name],**v))
            for mode,g in d['grid'].items():
                assert abs(g['gamma']-g['Gkl']-g['R'])<1e-8
                assert g['loss']==[d['loss'][mode+ij]for ij in ('00','10','01','11')]
                grids.append(dict(**base,turn=turn,mode=mode,**{k:v for k,v in g.items()if k!='loss'},
                                  **{'l'+k:t for k,t in zip(('00','10','01','11'),g['loss'])}))
            checks.append(dict(**base,turn=turn,native_kl=z['native_kl'],native_max=z['native_max'],
                native_top=z['first_agree'],native_seq=z['native_seq'],suffix=z['suffix'],peak=item['peak'],
                first_seconds=z['first_seconds'],gen_seconds=z['seconds'],page_seconds=item['timing']['total'],
                prefix_seconds=item['timing']['prefill'],encode_seconds=item['timing']['encode'],
                history_sha=z['history_sha'],logit_sha=d['hash']))
    return tuple(pd.DataFrame(rows)for rows in (pages,diag,grids,checks))
def roll(src,dest):
    a,d,g,v=collect(src)
    u=a.pivot(index='index',columns='arm',values='U')
    w=d.groupby(['index','arm']).kl.mean().unstack()
    contrasts=[]
    for left,right in [('q3F','loF'),('q3F','hiF'),('q2F','q3F'),('q3F','upF')]+[
        (x+'_'+m,x)for x in ['u33','u22','lo']for m in ('fixQ','fixKV','both','sham','alpha')]+[
        (x+'_fixQ',x+'_fixKV')for x in ['u33','u22','lo']]+[(x+'_fixQ',x+'_sham')for x in ['u33','u22','lo']]:
        dif=u[left]-u[right];saving=w[right]-w[left]
        contrasts.append(dict(left=left,right=right,U_gain=dif.mean(),win=int((dif>0).sum()),
            loss=int((dif<0).sum()),tie=int((dif==0).sum()),KL_saved=saving.mean(),
            pos=int((saving>0).sum()),neg=int((saving<0).sum())))
    summaries=a.groupby('arm')[['first','common','own','U','U_common','both','trunc','bytes_visual']].mean().join(d.groupby('arm')[['kl','alpha','D','Q','cross','T','recon_max']].mean())
    grid=g.groupby(['index','mode']).mean(numeric_only=True).reset_index()
    gm=grid.groupby('mode')[['l00','l10','l01','l11','g0','g1','gamma','Gkl','R']].mean()
    dest=Path(dest);dest.mkdir(exist_ok=False)
    for k,f in [('pages',a),('intervention',d),('grid',g),('control',v),('pair',pd.DataFrame(contrasts)),
                ('arms',summaries.reset_index()),('grid_mean',gm.reset_index())]:
        f.to_csv(dest/(k+'.csv'),index=False)
    print('independent document count',len(u),'native top',int(v.native_top.sum()),len(v),
          'native sequences',int(v.native_seq.sum()),'max KL',float(v.native_kl.max()))
    print(summaries.loc[['full','lo','hi','u22','u33','q3F','loF','u33_fixQ','u33_fixKV','u33_sham']].round(5).to_string())
    print(gm.round(6).to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    a=p.parse_args();roll(a.src,a.dest)

