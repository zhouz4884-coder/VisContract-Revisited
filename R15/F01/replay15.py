"""From a clean copy of the anonymous records recompute the reported statistics."""
import hashlib,json,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
H=lambda b:hashlib.sha256(b).hexdigest()
def main():
 if not __debug__: raise RuntimeError('do not disable assertions')
 lines=(D/'SHA256SUMS').read_text('utf-8').splitlines()
 with tempfile.TemporaryDirectory() as td:
  dest=Path(td).resolve()
  for line in lines:
   h,f=line.split('  ',1)
   p=D/f
   if not p.resolve().is_relative_to(D) or H(p.read_bytes())!=h:raise ValueError(f)
   if f.endswith('.zip'):continue
   q=dest/f;q.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,q)
  ix=json.loads((D/'records.json').read_bytes())
  assert H((D/'records.zip').read_bytes())==ix['sha256']
  with zipfile.ZipFile(D/'records.zip')as z:
   assert len(z.namelist())==len(ix['files']) and set(z.namelist())==set(ix['files'])
   for n,h in ix['files'].items():
    q=dest/n
    assert q.resolve().is_relative_to(dest/'public') and q.suffix=='.json'
    b=z.read(n);assert H(b)==h,n
    q.parent.mkdir(exist_ok=True,parents=True)
    with q.open('xb') as out:out.write(b)
  print('PASS',len(lines),'files and',len(ix['files']),'records',flush=True)
  for script in ('xi15_aggregate.py','pathstats15.py','slopecheck15.py','transfer15.py','verify_new15.py','integrity15.py','bridge_scores15.py','sensitivity15.py','audit_technical15.py'):
   subprocess.run([sys.executable,'-B',script],cwd=dest,check=True)
 if '--history'in sys.argv:
  subprocess.run([sys.executable,'-B','replay.py'],cwd=D/'history',check=True)
  print('PASS optional historical replay')
if __name__=='__main__':main()
