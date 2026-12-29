"""Cross-card technical repeat. First matched parent in each batch; excluded from statistics."""
import run11d as engine,sys
if __name__=='__main__':
    job,tag,bank=sys.argv[1:]
    assert tag in ('B','Q')and engine.ORDER[:4]==[0,1,24,25]
    engine.ORDER=[0,24]
    engine.run_all(job,tag,bank,'ub',hi='2')
