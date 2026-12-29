from pathlib import Path
import math,datetime,json,hashlib
import numpy as np
from choice_check import supplement
d=Path(__file__).resolve().parent
def KL(a):return np.logaddexp(0,a)-np.logaddexp(0,.75)-1/(1+math.exp(-.75))*(a-.75)
u=np.array([.5,.25]);v=np.array([1.,0.])
def opt(a,b):return float(np.clip(a@b/(b@b),0.,1.)) if b@b else 0.
vals=[dict(a=x,E=float((u-v*x)@(u-v*x)),KL=float(KL(x)))for x in (.1,.75,opt(u,v))]
np.testing.assert_allclose([x['E']for x in vals],[.2225,.125,.0625],atol=1e-12,rtol=0.)
np.testing.assert_allclose([x['KL']for x in vals],[.04899181,0,.00700065],atol=5e-9,rtol=0.)
assert opt(u,0*v)==0 and opt(8*u,8*v)==opt(u,v)
rng=np.random.default_rng(6122911);P=rng.standard_normal((8,2))
for x in vals:
 z=u-v*x['a'];np.testing.assert_allclose(P@z,(P/8)@(8*z));assert np.isclose((z*8)@(z*8),64*x['E'])
for g in [2,3,4,7]:
 for _ in range(32):
  x=rng.random((2,g,48))*100
  a=supplement(*rng.integers(0,4,(2,g)),*x,ids=list(range(g)),parent_ids=list(range(48)))
  assert abs(a['move'].mean())<=a['move_bound']+1.e-10
with (d/'math_checks.json').open('x')as f:json.dump(dict(projection=vals,scale=8,loss_ratio=64,mean_regret_checks=128,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f)
print(vals)
