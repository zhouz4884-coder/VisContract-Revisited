from pack12 import *
from types import SimpleNamespace
import tempfile
def synth():
 torch.manual_seed(6123012);torch.set_num_threads(1)
 rule=dict(heads=1,owner=[0,1,0],price=[512]*2,sources={'global':[0]})
 full=[tuple(torch.randn(1,1,103,128,dtype=torch.bfloat16)for _ in range(2))for i in range(2)]
 for k,v in full:k[:,:,4]=k[:,:,5];v[:,:,:2]=2
 p=SimpleNamespace(model=SimpleNamespace(rule=rule),full=full,start=103,s=3,N=100,delta=0)
 out=[]
 for co in ['rot','rtn','kivi']:
    sizes=[]
    if co=='kivi':cols,log=ext.build(p,True)
    for n in (['24','42']if co=='kivi'else['12','21']):
        layout=[list(map(int,n))]*2
        if co=='kivi':raw,cost,detail=ext.dump(p,layout,cols)
        else:
            sh=c.Shelf(p,co)
            raw,cost=sh.encode(layout,'LS')
        item=dict(layout=layout,header=len(raw)-sum(cost),bytes=len(raw),sha=H(raw),by_source=cost)
        pk=Pack(raw,item,p,co);sizes.append(len(raw));before=pk.blocks()
        if co!='kivi':assert all(torch.equal(u,v)for xb,yb in zip(before,sh.layout(layout,'LS'))for u,v in zip(xb,yb))
        for scope in [[0],[0,1]]:
            for mask in ['00','10','01','11']:
                read=pk.blocks([scope if b=='1'else []for b in mask],[1.5,.8])
                for i,pair in enumerate(read):
                    for t,a in enumerate(pair):
                        assert (not torch.equal(a,before[i][t]))==(i in scope and mask[t]=='1')
                        assert torch.equal(a[:,:,:p.s],full[i][t][:,:,:p.s])
                        if co=='kivi':assert torch.equal(a[:,:,p.s+96:],full[i][t][:,:,p.s+96:])
                assert H(raw)==item['sha']and all(torch.equal(a,b)for u,v in zip(before,pk.blocks(([0,1],[0,1]),[1.,1.]))for a,b in zip(u,v))
                out.append([co,n,len(scope),mask,len(raw)])
        if co=='rot':
            for t in range(2):
                ideal=c.parse_side(pk.cols[0][t][1][2*p.s*128:],'cpu',1,p.N,128,layout[0][t],0,t,'rot',True)
                assert torch.equal(ideal,pk.col(0,t,c.mult(layout[0][t],128))[:,:,p.s:])
        pk.summary()
    assert sizes[0]==sizes[1]
 corner=ext.test('cpu')
 X=torch.zeros(1,1,32,128,dtype=torch.bfloat16)
 X[...,0,0]=2**-24
 for side in [0,1]:
    for b in [2,4]:
        code,s,m,info=ext.encode(X,side,b,True);corner.append(info)
        assert info['underflow']and torch.isfinite(ext.decode(code,s,m,b,side)).all()
 z=dict(cases=out,kivi=corner,external=ext.AUTH,date=utc(),source=hfile(__file__),code=hfile(D/'pack12.py'))
 print('ok',len(out),len(corner),save(D/'tests/pack12.json',z))
if __name__=='__main__':synth()
