import os,sys,time
from tables17 import *
from pathlib import Path
def send(t,n,script,**kw):
    file=Path('runtime/queue_'+t+'_a')/(str(n)+'.json')
    d=dict(name=script,**kw)
    if script!='end':d['sha']=digest('src/'+script+'.py')
    tmp=file.with_suffix('.work')
    with tmp.open('x')as h:h.write(dump(d))
    os.link(tmp,file);tmp.unlink()
    print('sent',t,n,script,flush=True)
def fold(t,j,panels,rep=False):
    key='formal/lock_L.json'if t=='L'else'formal/lock.json'
    send(t,j,'worker17',panels=panels,repeat=rep,lock=digest(key))
def wait(t,n):
    q=Path('runtime/queue_'+t+'_a')/(str(n)+'.done')
    while not q.exists():time.sleep(5)
    time.sleep(.2)
    rec=json.loads(q.read_bytes())
    assert rec['status']=='ok',(t,n,rec)
    print(t,n,rec,time.strftime('%F %T'),flush=True)
def run(t,n):
    panels=['letter','number','xfer','deep','boxquery','offset_same','offset']
    if t!='L':panels+=['image','blank']
    panels+=['natural']
    fold(t,n,panels)
    wait(t,n)
    fold(t,n+1,panels,True)
    wait(t,n+1)
    send(t,n+2,'end')
    with Path('formal/'+t+'.sealed').open('x')as f:f.write(dump(dict(tag=t,panels=panels,time=time.time())))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
