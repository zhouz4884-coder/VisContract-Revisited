from panels16 import *
if job['ver']=='formal':
    path='formal/lock_L.json' if model.tag=='L' else 'formal/lock.json'
    assert sha(path)==job['lock']
    lock=read(path)
    for f,digest in lock['files'].items():assert sha(f)==digest,f
    for f,digest in lock['models'][model.tag]['refs'].items():assert sha(f)==digest,f
    assert all(t in lock['steps']+lock['steps_conditional']for t in job['tasks'])
dispatch(model,job)
