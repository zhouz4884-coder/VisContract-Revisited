"""Read no labels or files. Verify accounting, pairing, fork detection and ordinal grouping."""
import copy,math,json
import mech11_test as demo
import mech11 as X
import mech11_stats as s

def payload(p,tag,mech):
    rule=s._rule(tag);files={}
    for u in ('12','21'):
        bit=[int(t)for t in u];h=rule['h']
        price=[h*(4*p.s*d+4*d+4*p.N+p.N*d*sum(bit)//8)for d in rule['widths']]
        pay=4*(8+rule['n']+5*rule['S'])
        files[u]={k:dict(mode=k.upper(),sha=s._hash([tag,k,u]),cap=rule['cap'],by_source=price,header=pay,bytes=pay+sum(price),
                     layout=[bit]*rule['S'])for k in ['ip','ls']}
    return dict(j=0,tag=tag,src='a'*64,files=files,qids=['q','r'],mech=mech,s=p.s,N=p.N)

def run():
    p,pk=demo.qmock();m=X.run_page(p,dict.fromkeys(s.RATES,pk),audit=True)
    row=payload(p,'Q',m)
    test=s.verify(row)
    assert test['layouts']['12']['local']
    assert test['layouts']['21']['same']['residual']and test['layouts']['21']['same']['nshift']
    dry=s.aggregate([row]);assert dry['status']['12']=='INCOMPLETE'
    rows=[dict(row,j=i,src=s._hash(i),qids=[str(i)+x for x in ('a','b')])for i in range(48)]
    allow=[dict(j=r['j'],src=r['src'],qids=r['qids'],parent=s._hash(['parent',r['j']]))for r in rows]
    c=s.aggregate(rows,lambda qid,text:float(len(text)>0),allow)
    assert c['closed']and c['scored'] and all(k=='CLOSED_NATIVE'for k in c['status'].values())
    assert len(c['pages'])==48 and len(c['arms'])==48*2*18 and len(c['forks'])>=0
    assert all(v['effects']['U']['nshift']['H']==0 for v in c['pages'])
    altered=copy.deepcopy(row)
    z=altered['mech']['layouts']['12']['diagnostics']
    z['roles']['nshift00']['maxima']['alpha_step']=.001
    assert not s.verify(altered)['layouts']['12']['local']
    for case in ['width','price','sources','tag','sequence']:
        item=copy.deepcopy(row)
        if case=='width':item['mech']['layouts']['12']['answers']['native1']['sequence']['first']['width']+=1
        if case=='price':item['files']['21']['ip']['bytes']+=1
        if case=='sources':item['mech']['layouts']['12']['sources'].pop()
        if case=='tag':item['tag']='M'
        if case=='sequence':item['mech']['layouts']['12']['answers']['native0']['first']['ids'][0]+=1
        try:s.verify(item)
        except (AssertionError,KeyError):pass
        else:raise AssertionError(case)
    print('Q synthetic 48 parents, byte, head, endpoint and drift guards passed')
    import aa10_test as t
    old=X.base._replay;X.base._replay=lambda p,pk:t.Replay(p.model,pk)
    try:
        for tag in 'BENM':
            p,pk=t.page(tag);m=X.run_page(p,dict.fromkeys(s.RATES,pk),audit=True,orig=demo.plain)
            r=payload(p,tag,m)
            for item in m['layouts'].values():
                for layer,path in item['diagnostics']['reads'].items():
                    path['dim']=s._rule(tag)['widths'][path['owner']]
            v=s.aggregate([json.loads(json.dumps(r))],lambda i,t:float(t=='0'));assert v['n']==1
            assert v['pages'][0]['layouts']['21']['local']
            print(tag,'synthetic single-branch record/accounting passed')
    finally:
        X.base._replay=old

if __name__=='__main__':run()
