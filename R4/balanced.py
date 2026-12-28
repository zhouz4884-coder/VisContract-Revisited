"""Equal dollars and balanced layer incidence. Keep exactly the same quantity of query-ranked KV, change only WHEN it is accessed."""
import pilot as p
import sys
p.windows={
 'first':(20,21,22,23),'last':(24,25,26,27),
 'even':(20,22,24,26),'odd':(21,23,25,27),
 'abba':(20,23,24,27),'baab':(21,22,25,26)}
p.names=['full','quarter']+list(p.windows)+['q'+n for n in p.windows]+['all2']
for keys in [('first','last'),('even','odd'),('abba','baab')]:
    assert sorted(sum((list(p.windows[k]) for k in keys),[]))==list(range(20,28))
# Identical four pulse sizes; spread the integer remainder over low layers 15..19 common to every layout.
old=p.budget
def budget(name,i,N):
    if name in p.windows:
        target=13*((N+3)//4)
        small=(N+15)//16
        wide,r=divmod(target-9*small,4)
        return wide if i in p.windows[name] else small+int(i<15+r)
    return old(name,i,N)
p.budget=budget
write=p.write
def checked(path,x):
    if 'engine' in x:x.update(extra=p.sha(__file__),window=p.windows)
    write(path,x)
p.write=checked
if __name__=='__main__':p.main()
