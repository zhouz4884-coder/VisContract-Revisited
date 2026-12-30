from guard12 import *
import subprocess as sp
def events():
 return [json.loads(v) for v in (D/'jobs/run.jsonl').read_text(encoding='utf8').splitlines()if v.strip()]if (D/'jobs/run.jsonl').is_file()else []
def add(x):
 with (D/'jobs/run.jsonl').open('a')as f:f.write(json.dumps(x)+'\n')
def launch(card,jobs,after):
 if after!='-':
  while True:
   finished={u['job']:u['rc']for u in events()if u['stage']=='end'}
   if all(k in finished for k in after.split('+')):
    assert not any(finished[k]for k in after.split('+'))
    break
   time.sleep(15)
 for job in jobs:
    name,tag,script,*rest=job.split(',')
    assert name.isalnum()and script.endswith('.py')and tag in 'BENMQ' and not any(v['job']==name for v in events())
    lib='tf_new'if tag in 'BE'else'timm_lib'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,PYTHONPATH=os.pathsep.join([str(D),str(A),str(A/'deps'),str(A/lib),str(A/'kit')]))
    while True:
        dev=sp.check_output(['nvidia-smi','-i',card,'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        if int(dev[1])>22800:break
        print('busy',utc(),name,dev[1],flush=True);time.sleep(60)
    st=time.monotonic();now=utc()
    command=[sys.executable,'-Bu',str(D/script),name,tag,*rest]
    print('start',now,card,name,flush=True)
    with (D/(name+'.log')).open('x')as f:
        p=sp.Popen(command,env=env,cwd=A,stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL)
        add(dict(job=name,stage='start',utc=now,pid=p.pid,card=int(card),uuid=dev[0],lib=lib,cmd=[script,name,tag,*rest],program=hfile(D/script),when=time.time()))
        rc=p.wait()
    add(dict(job=name,stage='end',utc=utc(),rc=rc,wall=time.monotonic()-st,card=int(card),when=time.time()))
    print('end',utc(),name,rc,round(time.monotonic()-st,1),flush=True)
    if rc:raise SystemExit(rc)
 print('completed',flush=True)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],sys.argv[2])
