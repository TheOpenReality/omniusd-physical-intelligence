"""Download original YCB Google meshes from the YCB project. Attribution in ycb/sources.json."""
from pathlib import Path
import os,hashlib,subprocess,json,concurrent.futures,tarfile,shutil
src="https://ycb-benchmarks.s3.amazonaws.com/data/google/"
suite=json.loads(Path(__file__).with_name("ycb_suite.json").read_text())
names=suite["target"]+suite["test"]
root=Path(os.environ['BASE'])/'cache/ycb'
root.mkdir(exist_ok=True,parents=True)
def fetch(n):
 name=n+'_google_16k.tgz'
 p=root/name
 if not p.is_file():
    part=p.with_suffix('.part')
    subprocess.run(['curl','--connect-timeout','20','--max-time','1800','-fLsS','--retry','3',src+name,'-o',str(part)],check=True)
    part.replace(p)
 with tarfile.open(p) as tf:
    for m in tf.getmembers():
        if not m.isfile() or not m.name.startswith(n+'/google_16k/'):continue
        file=Path(m.name).name
        if file not in ['textured.obj','textured.mtl','texture_map.png','nontextured.ply']:continue
        dest=root/n/file
        dest.parent.mkdir(exist_ok=True)
        with tf.extractfile(m) as f,dest.open('wb') as out:shutil.copyfileobj(f,out)
 print(n,p.stat().st_size,[x.name for x in (root/n).iterdir()],flush=True)
 return dict(name=n,url=src+name,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
    records=list(pool.map(fetch,names))
 (root/'sources.json').write_text(json.dumps({'authors':'Calli et al., Yale-CMU-Berkeley dataset for robotic manipulation research, IJRR 2017','license':'https://creativecommons.org/licenses/by/4.0/','source':'https://ycb-benchmarks.s3.amazonaws.com/index.html','models':records},indent=2))
