from queue12 import events,utc,D
import subprocess as sp,shutil,sys,time,json
def sample():
    t0=time.time();queue=events()
    end={v['job']:v for v in queue if v['stage']=='end'}
    cards=[0.,0.];jobs={}
    for a in queue:
        if a['stage']=='end':continue
        name=a['job'];tag=a['cmd'][2]
        sec=t0-a['when']if name not in end else end[name]['wall'];i=a['card'];cards[i]+=sec
        close=end.get(name,{}).get('rc')
        job=dict(sec=round(sec,1),tag=tag,gpu=i,rc=close)
        if close is None:
            job['pid']=a['pid']
            if a['cmd'][0].startswith('calibrate'):
                job['slots']=sum((D/'cal'/name/(tag+'_'+c)/f'i{j:02d}.json').is_file()for c in ['rot','rtn','kivi']for j in range(12))
            else:job['pages']=sum((D/'jobs'/name/f'i{j:02d}.json').is_file()for j in range(48))
        jobs[name]=job
    gpu=sp.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True)
    return dict(at=utc(),hours=sum(cards)/3600,by_card=[n/3600 for n in cards],free=shutil.disk_usage(D).free,gpu=gpu.strip(),jobs=jobs)
if __name__=='__main__':
 if len(sys.argv)>1:
    z=sample();print(z['at'],round(z['hours'],3),[round(i,3)for i in z['by_card']],round(z['free']/1.e9))
    print([(k,v)for k,v in z['jobs'].items()if v['rc']is None]);print('failed',[k for k,v in z['jobs'].items()if v['rc']])
    print(z['gpu'])
 else:
    while not (D/'jobs/observer.stop').exists():
        try:
            with (D/'jobs/resources.jsonl').open('a')as out:out.write(json.dumps(sample())+'\n')
        except Exception as ex:print(utc(),type(ex).__name__)
        time.sleep(60)
    print('completed',utc())
