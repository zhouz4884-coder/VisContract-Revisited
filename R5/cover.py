"""Equal-cost set overlap intervention. Re-quantize each stored subset as its own physical groups.
Primary loss is at fixed text input, secondary endpoint is free answer. No task label."""
from pathlib import Path
import sys,time,json,math,torch,hashlib,random,os
import adapters as ad,scan,tasks
from adapters import t,b,a,write,sha
def altdata(u,idx,levels):
    data={}
    for i in levels:
        both=[]
        for side,x in enumerate(u['cache'][i]):
            v=x[0,:,u['s']:u['e'],:].index_select(1,idx)
            code,meta,_=b.codec(v,2,128,not side)
            low=b.expand(code,meta,2,128,not side)
            both.append(low)
        data[i]=both
    return data
class Contrast(scan.Ctrl):
    def __init__(self,net,u,pair,extra,plan):
        super().__init__(net,u,plan)
        self.extra=extra;self.pair=pair
    def state(self,l,g,side,text):
        y=super().state(l,g,side,text)
        if g in self.pair:
            j=self.pair.index(g)
            # First letter records support at the earlier block; second at the later.
            for row,name in enumerate(self.names):
                if len(name)==2 and name[0] in 'AB' and name[1] in 'AB':
                    y[row,:,self.u['s']:self.u['s']+self.u['m']]=self.extra[name[j]][l][side]
        return y
@torch.inference_mode()
def main():
    job,name,folder=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    cfg=Path(folder)/'choice.json';rule=json.loads(cfg.read_text());pair=rule['pairs']['proposed']
    net,proc=ad.load(name);G=net.G;assert G==rule['n']
    parts=os.getenv('R5_COVER','doc:27,text:24,chart:64').split(',')
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),rules=rule,choice=sha(cfg),source=parts))
    i,j=pair;A=1<<i;B=1<<j
    plan=[('bf',0),('full',0),('a',A),('b',B),('original',A|B),('AA',A|B),('AB',A|B),('BA',A|B),('BB',A|B),('repeat',A|B)]
    labels=[x for x,_ in plan];levels=[l for l in range(net.L) if l//net.group in pair]
    start=time.time();n=0
    for phase in parts:
        tag,limit=phase.split(':')
        for r in ad.iterate(tag,0,int(limit)):
            u=scan.pre(net,proc,r,4,n==0)
            x,active,_=a.feats(u['cache'],u['s'],u['e'],torch.float32)
            m=u['m'];tied=a.block(x,active,[m,2*m])
            assert torch.equal(tied[:m].sort().values,u['ord'])
            coin=random.Random('R5-coverage:'+r['src'])
            flips=torch.tensor([coin.getrandbits(1) for _ in range(m)],device='cuda')
            seq=torch.arange(m,device='cuda')
            one=tied[seq*2+flips].sort().values;two=tied[seq*2+1-flips].sort().values
            assert not torch.isin(one,two).any()
            alt={k:altdata(u,v,levels) for k,v in [('A',one),('B',two)]}
            def ctl():return Contrast(net,u,pair,alt,plan)
            y=ad.forward(net,u['pos'],u['inputs'],ctl(),len(plan),len(u['ctl']['teacher']))
            assert torch.equal(y[4],y[-1])
            met=scan.evaluate(y,plan)
            cur=ctl();cache=t.DynamicCache();ppos=u['pos']
            inp=u['ts'].expand(len(plan),-1);done=torch.zeros(len(plan),dtype=torch.bool,device='cuda')
            stop=torch.tensor(net.stop_r5,device='cuda');outs=[]
            t.ALL_ATTENTION_FUNCTIONS['sdpa']=cur
            try:
                for step in range(24):
                    cur.pre=step==0
                    pos=ad.position(net,ppos,inp.size(1),len(plan));ppos+=inp.size(1)
                    state=net.model.language_model(input_ids=inp,position_ids=pos,past_key_values=cache,use_cache=True,return_dict=True)
                    z=net.lm_head(state.last_hidden_state[:,-1]).float()
                    inp=z.argmax(-1,keepdim=True);outs.append(inp[:,0]);done|=(inp==stop[None]).any(-1)
                    if bool(done.all()):break
            finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
            output={}
            for k,seq in zip(labels,torch.stack(outs,1).tolist()):
                end=next((ii for ii,v in enumerate(seq) if v in net.stop_r5),len(seq))
                output[k]=dict(ids=seq[:end],text=proc.tokenizer.decode(seq[:end],skip_special_tokens=True).strip(),eos=end<len(seq))
            assert output['original']==output['repeat']
            write(d/f'i{n:04d}.json',dict(qid=r['qid'],src=r['src'],n=u['n'],m=m,ordinal=r['idx'],scores=met,output=output,dup=True,dataset=tag))
            n+=1
            del cur,alt,cache,state,u
            print(n,tag,round(time.time()-start,1),flush=True)
    print('completed',n)
if __name__=='__main__':main()
