"""Run on the workstation only when all model jobs and all prediction locks are complete."""
from base10 import *
import ast,functools,csv,math,numpy as np
S=P/'results';MAN={v['i']:{'sha':v['src'],'parent':v['parent'],'qids':v['qids']}for v in W['dev']}
def metric():
    f=safe('新文档样本/score_docnew.py')
    assert digest(f)=='945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c'
    funcs=[x for x in ast.parse(f.read_text(encoding='utf8')).body if isinstance(x,ast.FunctionDef)and x.name in ('canonical','distance','score')]
    assert len(funcs)==3
    def req(ok,why):
        if not ok:raise ValueError(why)
    mod=dict(require=req);exec(compile(ast.Module(body=funcs,type_ignores=[]),str(f),'exec'),mod)
    score=mod['score']
    assert score('  ALpha  ',['Alpha'])==1 and score('a',['ab'])==0 and score('', ['B'])==0
    return score
def answers():
    # R9 used public source shard, never a blind index or a candidate archive.
    import pyarrow.dataset as ds
    ids=[int(q.split(':')[-1])for v in W['dev']for q in v['qids']]
    assert len(ids)==len(set(ids))==96 and not (set(ids)&{int(v['qid'].split(':')[-1])for v in W['cal']})
    src=safe('R7/Doc_new/train-00003-of-00012.parquet')
    fields=['questionId','question','ucsf_document_id','answers']
    dataset=ds.dataset(str(src),format='parquet')
    field=ds.field('questionId')
    if 'string'in str(dataset.schema.field('questionId').type):ids=list(map(str,ids))
    records=dataset.to_table(columns=fields,filter=field.isin(ids))
    assert records.num_rows==96
    rows={'r8doc:'+str(x['questionId']):x for x in records.to_pylist()}
    official=metric()
    docs=rd(safe('R8/Doc_dialog/dialog96.json'))
    for j,v in enumerate(W['dev']):
        item=docs[v['i']];assert item['sha']==v['src'] and [q['id']for q in item['qs']]==v['qids']
        for q in item['qs']:
            r=rows[q['id']]
            assert H(r['ucsf_document_id'].encode())==v['parent'] and r['question']==q['q']
            assert r['answers'] and all(isinstance(t,str)and t.strip()for t in r['answers'])
            assert official(r['answers'][0],r['answers'])==1
    @functools.lru_cache(None)
    def grade(key,text):return official(text,rows[key]['answers'])
    return grade
def records(d,name,rr):
    assert rr;out=Path(d)/(name+'.csv');out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def score(grade,r,qids):
    a,b=[100*grade(i,r[k]['text'])for i,k in zip(qids,['first','own'])]
    return dict(U=min(a,b),first=a,second=b,both=float(min(a,b)==100),kl=float(np.mean(r['kl'])))
def first_fork(a,b):
    for phase in ['first','own']:
        u,v=a[phase],b[phase]
        x=u['ids']+([-1]if u['eos']else[]);y=v['ids']+([-1]if v['eos']else[])
        if x==y:continue
        i=next((j for j,(p,q) in enumerate(zip(x,y))if p!=q),min(len(x),len(y)))
        return dict(turn=phase,step=i+1,left_token=x[i]if i<len(x)else -2,right_token=y[i]if i<len(y)else -2)
    return dict(turn='none',step=0)
def boot(values,num=4):
    x=np.asarray(values,float);assert np.isfinite(x).all() and x.ndim==1
    a=np.random.default_rng(6122811).integers(0,len(x),(50000,len(x)))
    l,h,j,k=np.quantile(x[a].mean(1),[.025,.975,.025/num,1-.025/num])
    return dict(n=len(x),mean=x.mean(),lo=l,hi=h,lo_adj=j,hi_adj=k,w=int((x>1e-10).sum()),l=int((x< -1e-10).sum()),tie=int((np.abs(x)<=1.e-10).sum()))
def old(grade,d):
    import aa10_audit,aa10_report
    panels=[];rows=[];labels=[];reg=[]
    for tag in 'BENM':
        panels.append(aa10_audit.collect('Old',tag,score_id=grade,manifest=MAN))
        for j,v in enumerate(W['dev'][:24]):
            row=rd(S/f'Reg{tag}'/f'i{j:04d}.json')
            assert row['index']==v['i']and row['src']==v['src'] and row['same']==13 and row['kl_err']<1e-8
            for k,x in row['answers'].items():
                if k=='full':continue
                p,q=k.split('-');layout,g=q.split('_')
                rows.append(dict(tag=tag,j=j,cap=p,rate=next(r for r,u in W['spec'][tag]['initial'].items()if str(u['cap'])==p),
                          arm=layout,rule=g,bytes=row['files'][k]['bytes'],**score(grade,x,v['qids'])))
            a=rd(S/f'Old{tag}'/f'i{j:04d}.json')
            assert all(all(z)for z in a['reg'].values())and len(a['reg'])==17
            for k,x in a['a']['legacy']['answers'].items():reg.append(dict(tag=tag,j=j,arm=k,**score(grade,x,v['qids'])))
    records(d,'historical',rows);records(d,'legacy',reg)
    (d/'private.zh.md').write_text(aa10_report.render(panels),encoding='utf8')
def mainA(grade,d):
    import aa10_stats as a
    old(grade,d)
    return a.collect(grade,MAN,tags='BENM',out=d/'a23',stage='Second')
if __name__=='__main__':print('metric unit tests passed',metric()(' A ',['a']))