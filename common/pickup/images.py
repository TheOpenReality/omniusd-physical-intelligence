"""Decode all training images. Validate PTS, geometry, motion and visibility using isolated QA masks."""
from pathlib import Path
import os,json,sys,hashlib,time,argparse
import numpy as np
import av
from audit import OUT,digest,save_json
from export import CAMERAS,stats
GEN=Path(__file__).resolve().parent
RENDER_HASH=hashlib.sha256((GEN/'render.py').read_bytes()+(GEN/'surfaces.py').read_bytes()).hexdigest()
def read_mp4(path,n):
    small=[];summ=[];ts=[];centers=[]
    with av.open(str(path)) as c:
        assert len(c.streams.video)==1 and not c.streams.audio
        v=c.streams.video[0]
        v.thread_count=1
        assert (v.width,v.height,v.name,v.pix_fmt)==(640,480,'h264','yuv420p')
        assert float(v.average_rate)==25 and v.frames==n
        for f in c.decode(v):
            t=float(f.pts*f.time_base)
            ts.append(t)
            # One standard image decoder for both training and paired evaluation.
            arr=f.to_ndarray(format='rgb24')
            assert arr.shape==(480,640,3)
            summ.append(np.ascontiguousarray(arr[::4,::4,:].transpose(2,0,1)))
            img=f.reformat(width=256,height=192,format='rgb24',interpolation='AREA').to_ndarray()
            small.append(img)
    assert len(ts)==n and np.max(abs(np.array(ts)-np.arange(n)/25))<1e-6,ts[-1:]
    sample=np.stack(summ)
    low=np.stack(small)
    intensity=sample.mean(axis=(1,2,3))
    detail=sample.std(axis=(1,2,3))
    dif=np.abs(np.diff(low[:,::4,::4].astype(np.int16),axis=0)).mean(axis=(1,2,3))
    return low,stats(sample,image=True),dict(min_light=float(intensity.min()),max_light=float(intensity.max()),
           min_detail=float(detail.min()),max_change=float(dif.max()),fps=25,frames=n,sha256=digest(path))
def check_video(stem,make_cache=True):
    p=OUT/'video'/stem
    rec=json.loads((p/'scene.json').read_text())
    assert rec['render_sha256']==RENDER_HASH,'different renderer'
    raw=OUT/'raw'/(stem+'.npz')
    assert rec['raw_sha256']==digest(raw),'stale source'
    with np.load(raw) as d:
        info=json.loads(str(d['info']))
        assert rec['isolated_asset']==info['name']
        side=info['side'];n=len(d['action']);ph=d['phase']
    stamps=rec['stamps']
    # Renderer reference stamps check that exactly one output was delivered for each supplied state.
    # Dataset time is from the action stream, not renderer wall time.
    assert len(stamps)==n and None not in stamps and np.min(np.diff(stamps))>0
    m=np.array(rec['masks']);assert m.shape==(n,3,7)
    out=OUT/'rgb_cache';out.mkdir(exist_ok=True)
    reasons=[];met={};files={}
    for i,k in enumerate(CAMERAS):
        view=p/(k.split('cam_')[-1]+'.mp4')
        low,stat,feat=read_mp4(view,n)
        if feat['min_light']<1. or feat['max_light']>254.:reasons.append('blank_'+k)
        if (i==0 or i==side+1) and feat['max_change']<1.:reasons.append('static_'+k)
        if make_cache:
            tmp=out/f'{stem}-{i}.tmp.npy'
            np.save(tmp,low)
            tmp.replace(out/f'{stem}-{i}.npy')
        met[k]=stat;files[k]=feat
    initial=m[:4,0,0].min()
    wrist_peak=m[(ph==2)|(ph==3),side+1,0].max()
    high_fraction=np.mean(m[:,0,0]>20)
    hold_head=float(np.median(m[ph==5,0,0]))
    hold_wrist=float(np.median(m[ph==5,side+1,0]))
    # Visual acceptance is additional to the frozen physics test. It is fixed before primary video auditing.
    if initial<100:reasons.append('not_visible_at_reset')
    if wrist_peak<256:reasons.append('not_visible_during_approach')
    if high_fraction<.60:reasons.append('head_occluded')
    if hold_head<25 and hold_wrist<100:reasons.append('hold_occluded')
    result=dict(stem=stem,passed=not reasons,reasons=reasons,frames=n,stats=met,files=files,
           initial_head_pixels=int(initial),wrist_peak_pixels=int(wrist_peak),visible_head_fraction=float(high_fraction),
           hold_head_pixels=hold_head,hold_wrist_pixels=hold_wrist,renderer=RENDER_HASH,
           scene_sha256=digest(p/'scene.json'),raw_sha256=rec['raw_sha256'],render_s=rec['elapsed'])
    save_json(OUT/'audit'/('video_'+stem+'.json'),result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('patterns',nargs='+');p.add_argument('--force',action='store_true')
    p.add_argument('--no-cache',action='store_true')
    args=p.parse_args()
    n=0;passes=0
    for d in sorted({p for pat in args.patterns for p in (OUT/'video').glob(pat) if p.is_dir()}):
        s=d/'scene.json'
        if not s.exists() or json.loads(s.read_text()).get('render_sha256')!=RENDER_HASH:continue
        old=OUT/'audit'/('video_'+d.name+'.json')
        if not args.force and old.exists() and json.loads(old.read_text())['scene_sha256']==digest(s):continue
        r=check_video(d.name,not args.no_cache)
        print(d.name,r['initial_head_pixels'],r['wrist_peak_pixels'],round(r['visible_head_fraction'],3),r['reasons'],flush=True)
        n+=1;passes+=int(r['passed'])
    print(passes,'passed of',n,flush=True)
