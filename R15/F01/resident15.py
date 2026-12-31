"""Keep one verified model resident between per-stage runs; each job uses a fresh wrapper."""
from common15 import *
import importlib,traceback,gc
def serve(tag,label):
 guard()
 import newpage15
 m=newpage15.load_model(tag)
 env=dict(tag=tag,n=len(m.lm.layers),torch=str(torch.__version__),adapter=sha(Z/'newpage15.py'),card=int(os.environ['CUDA_VISIBLE_DEVICES']),prior=G.key(m.rule))
 assert m.rule==G.rd(G.fileok(G.A/G.old(tag)/'env.json',G.FROZEN[G.old(tag)+'/env.json']))['env']['prior']
 if tag in 'BE':save_rms(m)
 put('public/runtime_'+label+'.json',env)
 print('READY',tag,label,G.utc())
 for idx in range(50):
  task=Z/'private'/f'{label}_{idx}.json'
  start=time.monotonic()
  while not task.is_file():
   time.sleep(1)
   if time.monotonic()-start>1800:return
  time.sleep(.3)
  job=rd(task)
  if job.get('exit'):return
  assert job['model']==tag
  script=job['script'];assert script in ['path15','cal15','natural15','query15','warm15','eval15']
  assert all(sha(Z/p)==h for p,h in job['lock'].items())
  print('BEGIN',tag,label,idx,script,job['args'],G.utc())
  t=time.monotonic()
  try:
   for k in ('read15','newpage15','geom15','qread15',script):
    if k in sys.modules:del sys.modules[k]
   module=importlib.import_module(script)
   with torch.no_grad():module.run(m,*job['args'])
   status='OK'
  except Exception as ex:
   traceback.print_exc();status=type(ex).__name__
  gc.collect();torch.cuda.empty_cache()
  put(f'public/run_{label}_{idx}.json',dict(job=job,status=status,elapsed=time.monotonic()-t,utc=G.utc(),peak=torch.cuda.max_memory_allocated()))
  print('END',label,idx,status,'s',round(time.monotonic()-t,1))
  if status!='OK' and 'CUDA' in status:return
if __name__=='__main__':serve(*sys.argv[1:])
