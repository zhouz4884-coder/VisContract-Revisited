from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,sys,math
P=Path(__file__).resolve().parent;R=P/'results';R.mkdir(exist_ok=True)
sys.path[:0]=[str(P/'Natural'),str(P/'Doc_dialog'),str(P.parent/'R6'/'Doc_test'),str(P.parent/'R6')]
import score_natural as sn,score_r6doc as doc
from score import tab,digest
def read(name):return json.loads((R/(name+'.json')).read_bytes())
def put(name,d):
    (R/(name+'.json')).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1,default=lambda v:v.item())+'\n',encoding='utf8')
def ref(tag):return json.loads((P.parent/'R6'/'results'/('Price'+('Fix'if tag=='B'else '')+tag+'.json')).read_bytes())
def pool(base,csv):
    d=[q for f in sorted(R.glob(base+'?_summary.json'))for q in json.loads(f.read_bytes())['rows']]
    if d:pd.DataFrame(d).to_csv(R/(csv+'.csv'),index=False)
def natural(tag):
    name='Nat'+tag;z=read(name);v=z['env'];info=v['prior'];pr=ref(tag);rows=[]
    docs=json.loads((P/'Natural'/'natural64.json').read_bytes())
    assert len(docs)==len(z['items'])==64 and v['origin']==pr['attestation']['env']
    assert v['script']==digest(P/'natural_base.py') and v['engine']==digest(P/'engine4.py')
    for f,h in v['inputs'].items():assert h==digest(P/f if (P/f).is_file()else P/'Natural'/f)
    for i,(r,d) in enumerate(zip(z['items'],docs)):
        key=r['qid'];assert r['index']==i and key==d['qs'][0]['id']and r['src']==d['sha']
        a=r['output'];q=dict(tag=tag,image=r['src'],qid=key,round_id=d['qs'][0]['round_id'])
        total=r['inputs']['full']['n']*sum(info['price'])
        for k in ('flat','last','equal','cal','back','prev'):assert np.dot(info['price'],r['rows'][k])==math.ceil(r['inputs']['full']['n']/5)*sum(info['price'])
        for t in ('full','question_only'):
            assert a[t]['duplicate']==a[t]['div_last'] and r['inputs'][t]['length']+24<info['window']
            for j,u in a[t].items():
                n=('hist_'if t=='full'else 'alone_')+j
                q[n]=100*sn.score_id(key,u['text']);q['prefix_'+n]=100*sn.score_prefix_id(key,u['text']);q['cut_'+n]=int(not u['eos'])
        q['blind']=100*sn.score_id(key,a['blind']['text']);q['prefix_blind']=100*sn.score_prefix_id(key,a['blind']['text'])
        if r['native']:q['native']=int(r['native']==a['full']['full'])
        rows.append(q)
    f=pd.DataFrame(rows);assert f.image.is_unique and f.qid.is_unique and f.native.count()==8
    f.to_csv(R/(name+'_scores.csv'),index=False)
    s=dict(tag=tag,count=len(f),checked=int(f.native.count()),same=int(f.native.sum()))
    for k in f:
        if k not in ['tag','image','qid','native']:s[k]=float(f[k].mean())
    for x,y in [('hist_full','blind'),('hist_full','alone_full'),('hist_div_last','hist_div_flat'),('hist_div_last','hist_div_cal'),('hist_div_last','hist_full'),('hist_div_cal','hist_div_flat'),('hist_div_cal','blind')]:
        tab(s,x+'-'+y,(f[x]-f[y]).values,4)
    put(name+'_summary',dict(rows=[s]))
    print(tag, {k:round(s[k],2)for k in ('hist_full','blind','alone_full','hist_div_last','hist_div_flat','hist_div_cal','hist_div_back','hist_full-blind_family_lo','same')})
def dev(tag):
    import bits
    name='Dev'+tag;z=read(name);h=z['env'];r=ref(tag);fit=h['fit'];pr=r['env']
    assert fit['origin']==r['attestation']['env']and fit['layouts']==bits.assign(pr['prior'],pr,fit['cal'])
    assert [q['src']for q in fit['cal']]==[q['src']for q in pr['cal']]
    assert h['engine']==digest(P/'engine4.py')and h['solver']==digest(P/'bits.py')and h['train']==digest(P/'train8.py')
    assert len(z['items'])==96
    f=[]
    for i,(q,u) in enumerate(zip(z['items'],r['items'])):
        assert q['source']==u['src']and q['qid']==u['qid']and q['index']==i
        y=q['answers'];assert y['dup']==y['credit']
        a=dict(tag=tag,image=q['source'],qid=q['qid'])
        for k,x in y.items():
            a[k]=100*doc.score_id(q['qid'],x['text']);a['cut_'+k]=int(not x['eos'])
        if 'native'in q['check']:a['same']=int(q['check']['native']==y['full'])
        f.append(a)
    t=pd.DataFrame(f);assert t.image.is_unique and t.same.count()==8
    t.to_csv(R/(name+'_scores.csv'),index=False)
    s=dict(tag=tag,n=len(t),match=int(t.same.sum()),pad=z['items'][0]['check']['pad_kl'])
    for k in y:s[k]=float(t[k].mean())
    for k in ['cal','last','back','u33','u42','joint_rate','writer','prior','raw','read']:
        tab(s,'credit-'+k,(t.credit-t[k]).values,4)
    put(name+'_summary',dict(rows=[s]))
    print(tag,{k:round(s[k],3)for k in ['match','pad',*list(y)[:-1]]})
if __name__=='__main__':
    for n in sys.argv[1:]:
        {'Nat':natural,'Dev':dev}[n[:3]](n[3])
    pool('Nat','natural');pool('Dev','dev')