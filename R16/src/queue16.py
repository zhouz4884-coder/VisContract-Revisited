"""Queue for one offline model. Jobs do not use a network or unseal data."""
from pathlib import Path
import json,hashlib,time,os,sys
from freeze16 import sha,rd,ROOT
def send(tag,index,name,**more):
    queue=Path('runtime/queue_'+tag+'_a')
    path=queue/f'{index}.json'
    j={'name':name,**more}
    if name!='end':j['sha']=sha('src/'+name+'.py')
    tmp=path.with_suffix('.writing')
    with tmp.open('x')as f:json.dump(j,f)
    os.link(tmp,path);tmp.unlink()
    print('queued',tag,index,name,flush=True)
def jobs(t,first,replay=False,depth=False):
    lock='formal/lock_L.json' if t=='L' else 'formal/lock.json'
    spec=rd(lock);h=sha(lock)
    for f,v in spec['files'].items():assert sha(f)==v,(f,v)
    if replay:
        send(t,first,'recheck',lock=h,repeat=[[s,k]for s,k,step,*_ in spec['steps']if step=='core'])
    else:
        todo=spec['steps_conditional'] if depth else spec['steps']
        send(t,first,'experiment',ver='formal',lock=h,tasks=todo)
def llama():
    send('L',0,'pilot_calibration',limit=24,ver='a')
    send('L',1,'pilot',cases=[['text','predict'],['text','deep'],['askp','simple'],['askv','simple'],
         ['reword','core'],['repeat','core'],['newdigits','core'],['indent','style'],['pad','style'],['bridge','bridge']],ver='preL')
    send('L',2,'experiment',ver='cal2',tasks=[['cal','text','predict'],['cal','reword','predict'],
             ['cal','text','core'],['cal','reword','core'],['cal','askp','simple'],['cal','askv','simple']])
if __name__=='__main__':
    os.chdir(ROOT)
    if sys.argv[1]=='calL':llama()
    else:
        for tag in sys.argv[1]:
            jobs(tag,int(sys.argv[2]),'replay'in sys.argv,'depth'in sys.argv)
