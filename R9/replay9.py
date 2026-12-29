"""Independent pair replay of the real packet. No donor or reference answer."""
import sys,os,time,json,math,hashlib
from pathlib import Path
import torch
import core9 as c,engine4 as e,dialog_io as dc,low_archive as ar,archive as orig
def fill(m,split,plans,d):
    for j,p in enumerate(c.pages(m,split)):
        t0=c.cuda();fees={}
        for key,q in plans.items():
            assert c.identity(q)==key
            path=d/'files'/str(p.idx)/(key+'.bin')
            fees[key]=p.archive(q,path)
        c.write(d/f'i{j:04d}.json',dict(src=p.src,index=p.idx,N=p.N,s=p.s,files=fees,seconds=c.cuda()-t0))
        print(j,p.idx,len(fees),round(c.cuda()-t0,2),flush=True)
def render(ctrl,seqs):
    t0=c.cuda();a,y=ctrl.answer_rows(seqs)
    assert torch.equal(a[0],a[-1])and y[0]==y[-1]
    return y,c.cuda()-t0
def answer(m,output,source,layoutnames,split,solo,block=16):
    inputs=c.read('dialog96.json')
    plans={c.identity(layout):layout for layout in layoutnames.values()}
    names=list(plans)
    assert all(c.identity(v)==k for k,v in plans.items())
    for j,ix in enumerate(c.SPLIT[split]):
        book=inputs[ix]
        item=c.read(Path('../R8/Bank'+m.tag)/f'i{ix:04d}.json')
        assert item['src']==book['sha']==c.SPLIT['parents'][str(ix)]['sha']
        q1,q2=[q['q']for q in book['qs']];sep=item['sep']
        a=dc.suffix(m,sep,q1);responses={};stats={}
        times=dict(read=0.,first=0.,second=0.,setup=0.)
        checks={};origin=source/'files'/str(ix)
        for lo in range(0,len(names),block):
            t0=c.cuda();labels=names[lo:lo+block];pk=[]
            for k in labels:
                raw=(origin/(k+'.bin')).read_bytes()
                assert c.bill(m.rule,plans[k],item['N'],item['s'])==len(raw)
                pk.append(ar.parse(m,raw));stats[k]=dict(sha=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
            t1=c.cuda();times['read']+=t1-t0
            pk.extend([pk[0]]*(block+1-len(pk)))
            ctrl=ar.replay(m,pk);times['setup']+=c.cuda()-t1
            y,t=render(ctrl,[a]*len(pk));times['first']+=t
            own=[dc.suffix(m,sep,q1,u['text'],q2)for u in y]
            z,t=render(ctrl,own);times['second']+=t
            for k,t,u,v0 in zip(labels,own,y,z):
                responses[k]=dict(first=u,own=v0,hashes=[c.identity(a),c.identity(t)],length=[len(a),len(t)],own_batch_length=max(map(len,own)))
            del ctrl,pk
        solo_time=0.
        if solo=='all'or(solo=='sample'and j<4):
            for k in names:
                t=c.cuda();pkt=ar.parse(m,(origin/(k+'.bin')).read_bytes())
                handle=ar.replay(m,[pkt]);u=handle.answer_rows([a])[1][0]
                snd=dc.suffix(m,sep,q1,u['text'],q2);vv=handle.answer_rows([snd])[1][0]
                checks[k]=dict(first=u,own=vv,hashes=[c.identity(a),c.identity(snd)],length=[len(a),len(snd)])
                solo_time+=c.cuda()-t
        c.write(output/f'i{j:04d}.json',dict(src=item['src'],index=ix,qids=item['qids'],storage=stats,answers=responses,
            checks=checks,seconds=times,solo_seconds=solo_time,N=item['N'],s=item['s'],peak=torch.cuda.max_memory_allocated()))
        print(j+1,ix,len(responses),len(checks),round(sum(times.values())+solo_time,1),flush=True)
@torch.inference_mode()
def run(job,mode,source,split='dev',solo='sample'):
    s=Path(source);d=Path(job);d.mkdir(exist_ok=False)
    if mode=='grid':
        u=c.read(s/'env.json')
        assert u['forecast']==c.digest('Forecast/forecast.lock.json')and (s/'i0035.json').exists()
        plans={k+suffix:arr[i]for k,arr in u['tables'].items()for i,suffix in enumerate(('00','10','01','11'))}
        origin=c.digest(s/'env.json')
    elif mode=='write':
        plans=c.read(s);origin=c.digest(s)
    else:
        assert mode=='read'
        u=c.read(s/'env.json');plans=u['plans'];origin=c.digest(s/'env.json')
        assert u['split_name']==split
    tag='B';m=e.Model(tag)
    if mode!='write':removed=orig.strip(m)
    else:removed=[]
    c.write(d/'env.json',dict(**c.stamp(m,__file__),from_hash=origin,plans=plans,removed=removed,split_name=split,
                             data=c.digest('dialog96.json'),codec=c.digest(ar.__file__),mode=mode,solo=solo))
    if mode=='write':fill(m,split,{c.identity(q):q for q in plans.values()},d)
    else:answer(m,d,s,plans,split,solo)
    print('completed',len(c.SPLIT[split]),flush=True)
if __name__=='__main__':run(*sys.argv[1:])