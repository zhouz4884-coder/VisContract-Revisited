"""Isolate 15 local raw sources and recompute 27 outputs without overwriting results."""
from pathlib import Path
import tempfile,sys,numpy as np,pandas as pd,contextlib,io,shutil
from probe_summary import j,sha,R
import ring_summary,final_scores,seed_summary,joint_summary,project_summary,mini_summary,mini_panel,phase_summary,post_sensitivity,strict_control,probe_summary
tmp=tempfile.TemporaryDirectory(prefix='r5_regrade_')
d=Path(tmp.name)
names=['FilesMini','FilesFinal','RRing','WRing','ReplayG','ConfirmG','SeedG','JointG','ProjectG','LowG','PhaseG','PhaseH','RowG','FilesG','CalG','CalH']
for n in names:shutil.copyfile(R/(n+'.json'),d/(n+'.json'))
for module in [ring_summary,final_scores,seed_summary,joint_summary,project_summary,mini_summary,mini_panel,phase_summary,post_sensitivity,probe_summary]:
 module.R=d
with contextlib.redirect_stdout(io.StringIO()):
 final_scores.main();ring_summary.physical();ring_summary.confirm();seed_summary.run();joint_summary.run();project_summary.policy();project_summary.low();mini_summary.main();mini_panel.main();phase_summary.run('H');phase_summary.run('G')
err=[];equal=[]
for q in sorted(d.iterdir()):
 if q.stem in names:continue
 ref=R/q.name
 if not ref.exists()or sha(ref)!=sha(q):err.append(q.name)
 else:equal.append(q.name)
print('recomputed scoring outputs',len(equal),'nonidentical',err)
print('raw file metadata')
for k in ['FilesMini','FilesFinal','RRing','ReplayG','ConfirmG','SeedG','JointG']:
 obj=j(k);print(k,len(obj['items']),sha(R/(k+'.json'))[:15])
assert not err and len(equal)==27
tmp.cleanup()