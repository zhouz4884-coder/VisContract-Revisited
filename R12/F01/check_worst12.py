"""R12 §9.3 numerical replay only, at the two previously published R11 failure coordinates. No new arm or label."""
from guard12 import *
for f in ['qforward11.py','qcenter11b.py','run11d.py','mech11.py']:fileok(A/f,FROZEN[f])
import qforward11 as prior
from store12 import *
@torch.no_grad()
def probe(job,tag):
    assert tag=='Q'
    loc=D/'jobs'/job;loc.mkdir();m,env=setup(tag)
    save(loc/'env.json',env);page,ref,stamp=bind(m,0,'StartQ')
    b=Bank('StartQ',page,ref,'rot')
    records=[]
    prior.mech11._diag4=prior.diagnose
    for layout,name,step,worst in [('12','nshift10',0,9.592785835266113),('21','rawshift10',4,4.2713212966918945)]:
        prior.layout=layout;prior.mode=name
        prior.stats=[];prior.site=['first',step,27]
        old=b.get(layout);alt=b.get(layout+'_IP')
        oldkv=old.blocks();newkv=alt.blocks()
        typ,i,j=prior.mech11.qfields(name);assert (i,j)==(1,0)
        prior.ctrl=prior.mech11._Q(page,oldkv,newkv,typ,audit=True,probe=False)
        prior.mech11._dec(prior.ctrl,page,page.histories()[0],True,'first')
        q=prior.stats[0]
        assert q['step']==step and abs(q['old']-worst)<1.e-7 and q['new']<=1 and q['new_bad']==0
        assert max(q['ref_split'],q['ref_joint'])<1.e-10
        records.append({k:v for k,v in q.items()if k not in ['vals','maxima_worst']})
        print('check',layout,q['old'],q['new'],q['ref_split'],flush=True)
    print(save(loc/'checks.json',dict(technical_only=True,original=FROZEN['qforward11.py'],kernel=FROZEN['qcenter11b.py'],j=0,ref=stamp,
        evidence=records,execution=hfile(D/'execution.lock.json'),at=utc(),peak=torch.cuda.max_memory_allocated(),labels_opened=False)))
if __name__=='__main__':probe(*sys.argv[1:])
