"""Windows-to-lab public data transport. The SSH terminal connector is supplied outside the research files.
Only bytes covered by the locked model manifest can be promoted into the verified directory."""
from pathlib import Path
import sys,os,requests,json,hashlib,time,io,threading,concurrent.futures as cf
import paramiko,getpass
def connect(host,port,user):
    assert sys.stdin.isatty()and sys.stdout.isatty()
    c=paramiko.SSHClient();c.load_system_host_keys(str(Path.home()/'.ssh'/'known_hosts'));c.set_missing_host_key_policy(paramiko.RejectPolicy())
    c.connect(host,port=int(port),username=user,password=getpass.getpass('Console-SSH: '),timeout=10,auth_timeout=15,banner_timeout=10,look_for_keys=False,allow_agent=False)
    c.get_transport().set_keepalive(25)
    return c
def run(cmd):
    si,so,se=c.exec_command('set -eu; umask 077; cd '+root+'; '+cmd)
    o=so.read().decode()
    if so.channel.recv_exit_status():raise RuntimeError('failed remote data operation '+se.read().decode()[-160:])
    return o
def load(name,threads):
    ref=data[name]
    assert all(u.replace('-','').replace('_','').replace('.','').isalnum()and '..'not in u for u in [name]+list(ref['files']))
    base='relay/'+name+'/'
    run('mkdir -p '+base)
    url='https://www.modelscope.cn/api/v1/models/'+ref['repo']+'/repo'
    jobs=[];progress=[0];total=0;start=time.time();mu=threading.Lock()
    parts=run('cd '+base+'; for f in *.ok;do if test -e "$f"; then echo "$f";fi;done').splitlines()
    for k,meta in sorted(ref['files'].items(),key=lambda x:x[1]['Size']):
        size=meta['Size'];filepath=base+k
        run('if test ! -f '+filepath+';then truncate -s '+str(size)+' '+filepath+';fi')
        for a in range(0,size,32*2**20):
            b=min(size,a+32*2**20)
            if k+'.'+str(a)+'.ok'not in parts:jobs.append((k,a,b));total+=b-a
    print(name,'planned',total,len(jobs))
    def fetch(item):
        key,a,b=item;sz=ref['files'][key]['Size']
        for i in range(7):
            try:
                with requests.get(url,params={'Revision':'master','FilePath':key},timeout=(15,50),stream=True,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'}) as v:
                    if v.status_code in (401,403):raise PermissionError(key)
                    v.raise_for_status()
                    if v.status_code==206:assert v.headers['Content-Range']==f'bytes {a}-{b-1}/{sz}'
                    else:assert a==0 and b==sz
                    raw=v.content
                    assert len(raw)==b-a
                with c.open_sftp()as s:
                    s.get_channel().settimeout(65)
                    target=root+'/'+base+key
                    with s.file(target,'r+b',bufsize=0)as f:
                        f.seek(a);f.set_pipelined(True)
                        view=memoryview(raw)
                        for pos in range(0,len(view),131072):f.write(view[pos:pos+131072].tobytes())
                    with s.file(target+'.'+str(a)+'.ok','w')as f:f.write(str(len(raw)))
                with mu:
                    progress[0]+=len(raw)
                    if (progress[0]-len(raw))//(128*2**20)<progress[0]//(128*2**20):
                        print(name,progress[0]//10**6,'/',total//10**6,'MB',round(time.time()-start,1),'s',round(progress[0]/1e6/(time.time()-start),1),'MB/s')
                return
            except PermissionError:raise
            except Exception as e:
                print('retry',key,a,i,type(e).__name__);time.sleep(2+i)
        raise RuntimeError(key)
    with cf.ThreadPoolExecutor(max_workers=threads)as pool:list(pool.map(fetch,jobs))
    result=run('cd '+base+'; sha256sum '+' '.join(sorted(ref['files'])))
    actual={m.split()[1]:m.split()[0]for m in result.splitlines()}
    for k,m in ref['files'].items():assert actual[k]==m['Sha256'].lower(),k
    run('sha256sum catalog/'+name+'.json|cut -d " " -f1 >'+base+'verified.manifest')
    print('verified',name,len(actual),round(time.time()-start))
if __name__=='__main__':
    host,port,user,root,filename,threads=sys.argv[1:7]
    data=json.loads((Path(__file__).parent/'catalog6.json').read_bytes())
    c=connect(host,port,user);print('LINK_UP')
    log=Path(filename).open('x',encoding='utf8',buffering=1);sys.stdout=log
    try:
        for name in sys.argv[7:]:
            try:load(name,int(threads))
            except Exception as exc:print('FAILED',name,type(exc).__name__,str(exc)[:45])
        print('completed')
    finally:c.close();log.close()