"""Independent reread of Qsmoke2, Qfixed and Qequal. No new inference and no confirmation data."""
from pathlib import Path
import numpy as np,hashlib,json,math,ast
import pyarrow.parquet as pq
P=Path(__file__).resolve().parent;D=P/'results';V=P.parent
def H(x):return hashlib.sha256(x).hexdigest()
def sha(p):return H(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def l2(s):return ' '.join(s.casefold().split())
def lev(a,b):
    x=list(range(len(b)+1))
    for i,q in enumerate(a,1):
        y=[i]
        for j,w in enumerate(b,1):y.append(min(y[-1]+1,x[j]+1,x[j-1]+int(w!=q)))
        x=y
    return x[-1]
def score(pred,refs):
    t=l2(pred['text'])
    top=max(1-lev(t,r)/max(len(t),len(r),1)for r in map(l2,refs))
    return 100*top if top>.5 else 0.
def select():
    split=read(P/'split.json')
    assert len(split['smoke'])==4 and len(split['qwen'])==8 and split['dev'][:8]==split['qwen']
    ix=set(split['smoke']+split['qwen']);assert len(ix)==12
    locked=read(V/'R8/Doc_dialog/selection.lock')['main']['dialog96']
    assert len({locked[i]['parent']for i in ix})==12
    byrow={row:(i,j)for i in ix for j,row in enumerate(locked[i]['rows'][:2])}
    pf=pq.ParquetFile(V/'R7/Doc_new/train-00003-of-00012.parquet')
    # Project only the 24 previous development questions.
    refs={};offset=0
    for l in range(pf.num_row_groups):
        end=offset+pf.metadata.row_group(l).num_rows
        rids=sorted(k for k in byrow if offset<=k<end)
        if rids:
            x=pf.read_row_group(l,columns=['ucsf_document_id','questionId','answers']).take([k-offset for k in rids]).to_pylist()
            for r,k in zip(x,rids,strict=True):
                i,j=byrow[k];entry=locked[i]
                assert H(r['ucsf_document_id'].encode())==entry['parent'] and 'r8doc:'+str(r['questionId'])==entry['qid'][j]
                refs[entry['qid'][j]]=r['answers']
        offset=end
    assert len(refs)==24
    return split,locked,refs
def boot(v):
    x=np.asarray(v);y=np.random.default_rng(9281).choice(x,(60000,len(x))).mean(1)
    return dict(avg=x.mean(),median=np.median(x),CI95=np.quantile(y,[.025,.975]).tolist(),
         CI2=np.quantile(y,[.0125,.9875]).tolist(),positive=int(sum(x>0)),negative=int(sum(x<0)),
         loo_min=min((x.sum()-x)/(len(x)-1)),loo_max=max((x.sum()-x)/(len(x)-1)))
def replay(name,label):
    d=D/name;env=read(d/'env.json');ids=split[label]
    assert env['indices']==ids and env['split']==sha(P/'split.json') and env['uuid']
    for k,f in [('driver','q9_run.py'),('core','q9_core.py'),('codec','q9_codec.py'),('safe_driver','q9_safe.py')]:
        assert env[k]==sha(P/f)
    assert len(list(d.glob('i*.json')))==len(ids)
    arms=[v[0]for v in env['arms']];assert len(arms)==45
    ctrl=[];scores=[];kl=[];grid=[];stats=[]
    for i,x in enumerate(ids):
        q=read(d/f'i{i:04d}.json');r=locked[x]
        assert q['index']==x and q['src']==r['sha'] and q['qids']==r['qid'][:2]
        n=q['n'];u=q['codes']
        assert n==q['cut']-q['s'] and u['verified']==112
        assert u['order_sha']==H(np.array(u['order'],dtype='<i4').tobytes())
        assert sorted(u['order'])==list(range(n))
        assert u['tariff']['2']==2048+272*n and u['tariff']['3']==2048+400*n
        assert u['tariff']['lo']<=u['tariff']['3']<=u['tariff']['hi'] and u['tariff']['hi']-u['tariff']['lo']<=2048
        assert all(u['total'][k]==sum(u['tariff'][v]for v in actions) for k,actions in env['layouts'].items())
        assert sorted(h for z in q['groups']for h in z['keys'])==sorted(arms)
        for z in q['groups']:
            hist={q['first']['answers'][h]['text']for h in z['keys']}
            assert len(hist)==1 and z['same']==(next(iter(hist))==q['first']['answers']['full']['text'])
            if z['same']:assert z['history_sha']==q['second']['history_sha']
        ctrl.append((n,q['peak'],q['timing']['total']))
        row={}
        for name0 in arms:
            a=q['first']['answers'][name0];b=q['second']['answers'][name0];c=q['own'][name0]
            sa=score(a,refs[r['qid'][0]]);sb=score(b,refs[r['qid'][1]]);sc=score(c,refs[r['qid'][1]])
            row[name0]=(sa,sb,sc,min(sa,sc),100*int(sa==100 and sc==100))
        scores.append(row)
        kl.append({k:sum(q[j]['diagnostic']['loss'][k]for j in ['first','second'])/2 for k in arms})
        for turn in ['first','second']:
            w=q[turn];v=w['answers'];d0=w['diagnostic'];h=w['trace']['head']
            assert w['native']==v['full']==v['dup'] and w['first_agree']
            assert v['u33']==v['u33_noop']==v['u33_self']
            assert w['trace']['qhash']['u33']==w['trace']['qhash']['after']
            for nm in arms:
                x0=h[nm]
                assert abs(x0['T']-x0['D']-x0['Q']-x0['cross'])<1.e-4
                assert abs(x0['T']-x0['D_reverse']-x0['Q_reverse']-x0['cross_reverse'])<1.e-4
            for nm in ('full','u33','u33_self','u33_noop','grid00','lock00','mass00','wrong00'):
                assert h[nm]['patched2']==0
            for k in ('lo','u22','u33'):
                assert h[k]['alpha']==h[k+'_fixQ']['alpha']==h[k+'_fixKV']['alpha']
            grid.append(d0['grid']['grid'])
            stats.append((w['native_kl'],w['native_max'],max(item['recon_max']for item in h.values())))
    print(name,ids,'rows/peak/seconds',np.array(ctrl).max(0),'native/KL/residual',np.max(stats,0))
    for mode in ('full','u22','u33','lo','hi','loF','hiF','q3F','q2F','upF','grid00','grid01','grid10','grid11'):
        print(mode,np.mean([x[mode] for x in scores],0),np.mean([x[mode]for x in kl]))
    for k in ('lo','u22','u33'):
        for z in ('fixQ','fixKV','sham','alpha','both'):
            gap=np.array([v[k+'_'+z][3]-v[k][3] for v in scores])
            saving=np.array([v[k]-v[k+'_'+z]for v in kl])
            print(k,z,'U rescued/hurt',sum(gap>0),sum(gap<0),'KL',saving.mean(),np.median(saving))
    print('grid natural',np.mean([[v['g0'],v['g1'],v['Gkl'],v['R'],v['gamma']]for v in grid],0))
    if name=='Qfixed':
        print('lo fixQ one page share',max(y['lo']-y['lo_fixQ']for y in kl)/sum(y['lo']-y['lo_fixQ']for y in kl))
def equal():
    ed=D/'Qequal';qf=D/'Qfixed';e=read(ed/'env.json');assert e['source_env']==sha(qf/'env.json')
    assert e['equal']==sha(P/'q9_equal.py') and e['indices']==split['qwen']
    stats={k:[]for k in ('grid','mass','lock','wrong')};tl=[];pristine=[]
    for i,index in enumerate(split['qwen']):
        a=ed/f'i{i:04d}.json';b=qf/f'i{i:04d}.json'
        d=read(a);ref=read(b)
        assert d['ref_sha']==sha(b) and d['index']==index and d['src']==ref['src'] and d['codes_sha']==ref['codes']['codes_sha']
        expected=28*2048+(25*400+3*336)*d['n']
        assert all(d['bytes']['grid'+v]==expected for v in ('00','10','01','11'))
        for j,(turn,pred)in enumerate(zip(d['turns'],('first','second'),strict=True)):
            assert turn['top_agree'] and turn['history_sha']==ref[pred]['history_sha']
            file=ed/f'pred{i:04d}_{j}.json'
            assert sha(file)==turn['forecast']
            fore=read(file)
            assert fore['history_sha']==turn['history_sha'] and fore['schedule'][0]['grid11']==e['layouts']['grid10']
            assert turn['head']['qhash']['grid00']==turn['head']['qhash']['after']
            tl.append(len(set(turn['top']['grid'+v]for v in ['00','10','01','11'])))
            pristine.append(all(turn['top']['full']==turn['top']['grid'+v]for v in ['00','10','01','11']))
            for mode,t in turn['grids'].items():
                assert all(t[k]==v for k,v in fore['pre'][mode].items())
                g0=t['l10']-t['l00'];g1=t['l11']-t['l01'];gp=t['pred']-t['l01']
                x=np.array([g0,g1,gp,g1-g0,gp-g0,g1-gp])
                assert np.allclose(x,[t[k]for k in ('g0','g1','g1_pred','gamma','Gkl','R')],rtol=0,atol=1e-10)
                stats[mode].append(x)
    print('same tokens across four cells',sum(v==1 for v in tl),'all equal to full',sum(pristine))
    agg={k:np.array(v).reshape(8,2,6).mean(1)for k,v in stats.items()}
    for k,a in agg.items():print(k,a.mean(0),boot((a-agg['grid'])[:,-1]))
    for j,k in enumerate(['g0','g1','pred','gamma','Gkl','R']):print(k,boot(agg['grid'][:,j]))
    print('g1 correct predictions',sum(agg['grid'][:,1]*agg['grid'][:,2]>0))
    print('signed/abs R fraction',max(abs(agg['grid'][:,-1]))/abs(agg['grid'][:,-1].sum()),max(abs(agg['grid'][:,-1]))/abs(agg['grid'][:,-1]).sum())
if __name__=='__main__':
    split,locked,refs=select()
    replay('Qsmoke2','smoke');replay('Qfixed','qwen');equal()

