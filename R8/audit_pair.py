"""Shape-matched same-question diagnostic. First answers frozen from the primary protocol."""
from pathlib import Path
import torch,json,time,sys
from engine4 import Model,write,digest
import archive as a,dialog_io as dc
@torch.inference_mode()
def run(job,tag):
    m=Model(tag);gone=a.strip(m);d=Path(job);d.mkdir(exist_ok=False)
    bank=Path('Bank'+tag);qa=Path('Talk'+tag)
    names=['full','cal','qcredit','qu33']
    write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),removed=gone,names=names,
          bank=digest(bank/'env.json'),questions=digest('dialog96.json'),qa=digest(qa/'env.json')))
    t0=time.time()
    for i,z in enumerate(a.read_json('dialog96.json')):
        page=bank/f'p{i:04d}'
        previous=a.read_json(qa/f'i{i:04d}.json')
        info=a.read_json(bank/f'i{i:04d}.json')
        assert previous['src']==info['src']==z['sha']
        q1,q2=[q['q']for q in z['qs']]
        sep=info['sep'];old=previous['answers']
        packets=[a.parse(m,(page/(k+'.bin')).read_bytes())for k in names]
        states=[dc.suffix(m,sep,q1,old[k]['first']['y']['text'],q2)for k in names]
        ctrl=a.replay(m,packets*2)
        pad=states+[states[0]]*len(names)
        x,y=ctrl.answer_rows(pad)
        for j in range(len(names)):
            if states[j]==states[0]:assert torch.equal(x[j],x[j+len(names)])and y[j]==y[j+len(names)]
        if i==0:
            u,c=ctrl.answer_rows(pad);assert torch.equal(u,x)and c==y
        report={}
        for j,k in enumerate(names):
            q=old[k];own,fixed=y[j],y[j+len(names)]
            row=dict(own=own,fixed=fixed,same_history=states[j]==states[0])
            if (states[j]==states[0] and q['own']['y']!=q['fixed']['y'])or k in previous['solo']and previous['solo'][k][1]!=q['own']['y']or own!=q['own']['y']:
                one=a.replay(m,[packets[j]]);a0,b0=one.answer_rows([states[j]])
                a1,b1=one.answer_rows([states[j]])
                assert torch.equal(a0,a1)and b0==b1
                lp=torch.stack([a0[0],x[j]]).log_softmax(-1)
                row.update(matched_solo=b0[0],first_kl=float((lp[0].exp()*(lp[0]-lp[1])).sum().clamp_min(0)),maxdiff=float(abs(a0[0]-x[j]).max()))
            report[k]=row
        write(d/f'i{i:04d}.json',dict(src=z['sha'],index=i,qids=info['qids'],answers=report))
        print(i+1,round(time.time()-t0,2),flush=True)
    print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])