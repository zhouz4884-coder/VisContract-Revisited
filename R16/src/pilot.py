from run16 import *
m=model
caldata=panels('cal')
q=Routine(m,'text','preflight')
stamp=time.time()
for variant,phase in job['cases']:
    for vocab in ['number','letter']:
        t=time.time()
        items=caldata['cal_0000',vocab]
        q.bind(items,variant)
        q.build(phase,True,True)
        row=q.collect()
        json.dumps(row,allow_nan=False)
        print('accepted',variant,phase,vocab,round(time.time()-t,2),torch.cuda.max_memory_allocated(),len(row['obs']),len(row['pred']),q.nums.get('cut','-'),flush=True)
        dst=Path('private')/job['ver']/m.tag/(variant+'_'+phase+'_'+vocab+'.json')
        write(dst,row)
