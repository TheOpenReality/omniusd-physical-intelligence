"""Isaac Sim RTX, replay measured body transforms into a stopped rendering stage."""
from pathlib import Path
import json, os, time, traceback, subprocess, contextlib, sys, hashlib
import numpy as np
import omni.usd,omni.timeline,carb
import omni.replicator.core as rep
from pxr import Usd,UsdGeom,UsdShade,UsdLux,Gf,Sdf,UsdPhysics
from scipy.spatial.transform import Rotation as R
from env.camera_manager.capture.render_sync import zero_delay_active, dispatcher_time
OUT=Path(os.environ['OUT'])
ROOT=Path(os.environ['USDROOT'])
ROBOT=Path(os.environ['ROBOT'])
ASSETS={x['id']:x for path in [OUT/'inventory.jsonl',OUT/'ycb_inventory.jsonl'] if path.exists()
        for x in map(json.loads,path.read_text().splitlines())}
RES=(640,480)
FPS=25
CAMS=['high','left_wrist','right_wrist']
FFMPEG=Path(os.environ['X5_FFMPEG']) if os.environ.get('X5_FFMPEG') else 'ffmpeg'
def local(xyz,rpy):
    t=np.eye(4)
    t[:3,3]=xyz;t[:3,:3]=R.from_euler('xyz',rpy).as_matrix()
    return t
HEAD=local([0,-.41,.543],[np.pi/6,0,0])
WRIST=local([0,0,.001],[0,np.deg2rad(-80),0])@local([0,0,0],[0,0,-np.pi/2])
def matrices(data):
    flat=data.reshape(-1,7)
    T=np.tile(np.eye(4),(len(flat),1,1))
    T[:,:3,:3]=R.from_quat(flat[:,3:]).as_matrix()
    T[:,:3,3]=flat[:,:3]
    return T.reshape(*data.shape[:-1],4,4)
def measured(s,path):
    p=s.GetPrimAtPath(path)
    assert p,path
    x=UsdGeom.Xformable(p)
    orig=np.asarray(x.GetLocalTransformation())
    assert np.allclose(np.linalg.norm(orig[:3,:3],axis=1),1,atol=1e-5),orig
    x.ClearXformOpOrder()
    op=x.AddTransformOp(opSuffix='measured')
    x.SetResetXformStack(True)
    return op
def set_pose(op,t):
    op.Set(Gf.Matrix4d(t.T.tolist()))
def box(s,name,dims,xyz,color):
    shape=UsdGeom.Cube.Define(s,'/World/Studio/'+name)
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    shape.AddScaleOp().Set(Gf.Vec3f(*dims))
    return shape.CreateDisplayColorAttr([color])
class Studio:
 def __init__(self,app,qa=True):
    assert zero_delay_active()
    self.app=app
    self.timeline=omni.timeline.get_timeline_interface()
    self.timeline.stop()
    cfg=carb.settings.get_settings()
    for key,v in {'/app/viewport/grid/enabled':False,'/app/viewport/axis/enabled':False,
                  '/rtx/post/aa/op':0,'/rtx/post/motionblur/enabled':False,
                  '/rtx/post/dof/enabled':False,'/rtx/post/tonemap/autoExposure/enabled':False,
                  '/rtx/raytracing/subframes':1,'/rtx/raytracing/fractionalCutoutOpacity':False}.items():
        cfg.set(key,v)
    context=omni.usd.get_context()
    context.new_stage()
    self.s=s=context.get_stage()
    UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s,1.)
    s.SetDefaultPrim(UsdGeom.Xform.Define(s,'/World').GetPrim())
    self.table=box(s,'Desk',(1.44,1.10,.043),(0.,0.,-.0225),(.51,.42,.32))
    import surfaces,importlib
    importlib.reload(surfaces)
    self.top=surfaces.desktop(s)
    box(s,'Edge',(1.444,1.104,.023),(0.,0.,-.033),(.12,.135,.14))
    box(s,'Floor',(7.,7.,.05),(0.,0.,-.795),(.15,.17,.20))
    box(s,'Back',(7.,.04,4.),(0.,1.65,1.),(.54,.58,.60))
    for side in (-1,1):
        box(s,'Side'+('B' if side>0 else 'A'),(.04,5.,4.),(side*2.,0.,1.),(.45,.53,.58))
        for j in (-1,1):
            box(s,'Leg'+str(side+1)+str(j+1),(.05,.05,.725),(side*.65,j*.48,-.4),(.15,.17,.19))
    self.sky=UsdLux.DomeLight.Define(s,'/World/Sky')
    self.sky.CreateIntensityAttr(620.)
    self.key=UsdLux.DistantLight.Define(s,'/World/Key')
    self.key.CreateIntensityAttr(1600.)
    self.key.CreateAngleAttr(12.)
    self.lightrot=self.key.AddRotateXYZOp()
    self.robots=['/World/Left','/World/Right']
    for arm in self.robots:
        s.DefinePrim(arm).GetReferences().AddReference(str(ROBOT/'ARX.usd'))
    self.ops=None;self.objname=None
    self.cams=[];self.rps=[];self.ann=[];self.seg=[]
    for j,name in enumerate(CAMS):
        path='/World/Camera_'+name
        cam=UsdGeom.Camera.Define(s,path)
        cam.CreateFocalLengthAttr(10. if not j else 13.)
        aperture=22.212 if not j else 20.955
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(aperture*.75)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.005,10.))
        op=measured(s,path)
        set_pose(op,HEAD);self.cams.append(op)
        rp=rep.create.render_product(path,RES,name='Pickup_'+name)
        ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu')
        ann.attach([rp])
        self.rps.append(rp);self.ann.append(ann)
        if qa:
            aux=rep.AnnotatorRegistry.get_annotator("instance_id_segmentation",device="cpu")
            aux.attach([rp])
            self.seg.append(aux)
    self.frame_stamps=[]
 def setup(self,layout,names,paths):
    s=self.s
    assert self.objname is None
    if self.ops is None:
        self.names=list(names)
        self.ops=[[measured(s,arm+'/'+str(n)) for n in names] for arm in self.robots]
    assert list(names)==self.names
    self.sensor=self.names.index('camera')
    seed=layout['seed']+90123
    rng=np.random.default_rng(seed)
    colors=[(.40,.28,.205),(.53,.43,.33),(.32,.36,.395),(.52,.535,.525),(.22,.27,.28),(.48,.36,.24)]
    color=(np.array(colors[int(rng.integers(len(colors)))])*rng.uniform(.85,1.10)).tolist()
    self.table.Set([Gf.Vec3f(*color)])
    sky,key=rng.uniform(450,700),rng.uniform(950,1700)
    rot=[rng.uniform(19,41),rng.uniform(-29,29),rng.uniform(-150,150)]
    self.sky.GetIntensityAttr().Set(sky)
    self.key.GetIntensityAttr().Set(key)
    self.lightrot.Set(Gf.Vec3f(*rot))
    self.scene=dict(seed=seed,color=color,sky=sky,key=key,rot=rot,apertures=[22.212,20.955,20.955],
                    focal_lengths=[10.,13.,13.],head=HEAD.tolist(),wrist=WRIST.tolist())
    self.scene.update(self.top(rng,color))
    self.objname=layout['scene']
    self.ids=[a['name'] for a in layout['poses']]
    for i,name in enumerate(self.ids):
        ref=ROOT/ASSETS[name]['path']
        root=f'/World/Item{i:02d}'
        UsdGeom.Xform.Define(s,root)
        s.DefinePrim(root+'/Object').GetReferences().AddReference(str(ref))
    self.parts=[measured(s,str(path)) for path in paths]
    self.scene['objects']=self.ids
 def pose(self,links,item):
    with Sdf.ChangeBlock():
        for j,arm in enumerate(self.ops):
            for op,t in zip(arm,links[j],strict=True):set_pose(op,t)
            set_pose(self.cams[j+1],links[j,self.sensor]@WRIST)
        for op,t in zip(self.parts,item,strict=True):set_pose(op,t)
 def capture(self,record=True):
    t=dispatcher_time()
    self.app.update()
    t1=dispatcher_time()
    if not record:return
    for k in range(4):
        if t1!=t and t1 is not None:break
        self.app.update()
        t1=dispatcher_time()
    assert not self.timeline.is_playing()
    self.frame_stamps.append(t1)
    rgb=np.stack([a.get_data()[:,:,:3] for a in self.ann])
    assert rgb.shape==(3,480,640,3) and rgb.dtype==np.uint8,rgb.shape
    return rgb
 def close(self):
    for ann,rp in zip(self.seg,self.rps):ann.detach([rp.path])
    for ann,rp in zip(self.ann,self.rps):
        ann.detach([rp.path]);rp.destroy()
    for _ in range(3):self.app.update()
import re
def masks(ann,first=False):
    result=ann.get_data()
    labels=result['info']['idToLabels']
    img=result['data'].reshape(480,640)
    groups=[[] for _ in range(10)]
    for key,label in labels.items():
        m=re.search(r'/World/Item([0-9][0-9])/',str(label))
        if m:groups[int(m[1])].append(int(key))
    count=np.bincount(img.ravel().astype('int64')) if int(img.max())<100000 else None
    if count is None:
        values,pix=np.unique(img,return_counts=True)
        hist=dict(zip(values,pix))
        counts=[sum(int(hist.get(k,0)) for k in ids) for ids in groups]
    else:counts=[sum(int(count[k]) for k in ids if k<len(count)) for ids in groups]
    if first:
        boxes=[]
        for ids in groups:
            y,x=np.where(np.isin(img,ids))
            boxes.append([int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None)
        print('INITIAL_MASK',counts,str(labels)[:165],flush=True)
        return counts,boxes
    return counts,None
def video(studio,where,meta,let,shared):
    from PIL import Image
    start=time.monotonic()
    layout=meta['layout']
    with np.load(where/(let+'_raw.npz')) as d:
        links=matrices(d['links'][:-1:10]);item=matrices(d['item'][:-1:10])
        info=json.loads(str(d['info']));ph=d['phase']
        if let=='A':studio.setup(layout,d['link_names'],d['paths'])
    studio.pose(links[0],item[0])
    for _ in range(26 if let=='A' else 5):studio.capture(False)
    for _ in range(300):
        if not omni.usd.get_context().get_stage_loading_status()[2]:break
        studio.capture(False)
    # On a cold renderer, wait for real RGB frames from all three views
    # while still at the reset pose, before using the usual lighting warm-up.
    ready_start=time.monotonic()
    for tick in range(30000):
        shapes=[a.get_data().shape for a in studio.ann]
        if all(len(shape)==3 and shape[:2]==(480,640) and shape[2]>=3 for shape in shapes):break
        if tick%200==0:print('CAMERA_WARMUP',let,tick,shapes,round(time.monotonic()-ready_start,2),flush=True)
        if time.monotonic()-ready_start>600:raise RuntimeError(('camera reset timeout',shapes))
        studio.capture(False)
        time.sleep(.02)
    else:raise RuntimeError('No valid initial RGB')
    print('CAMERAS_READY',let,tick,shapes,flush=True)
    # Warm the RTX lighting history at rest after changing from a raised arm.
    for _ in range(studio.scene.get("reset_warmup",112)):studio.capture(False)
    if let=='A':shared['poses']=(links[:4].copy(),item[:4].copy())
    else:
        assert np.allclose(links[:4],shared['poses'][0],atol=1e-5,rtol=0)
        assert np.allclose(item[:4],shared['poses'][1],atol=1e-5,rtol=0)
    # RTX stochastic sampling varies even for an unchanged pose. Independently
    # integrate two static reset observations before comparing the two branches.
    reset_samples=studio.scene.get("reset_samples",16)
    total=np.zeros((3,480,640,3),dtype=np.float32)
    for _ in range(reset_samples):total+=studio.capture()
    reset=np.rint(total/reset_samples).astype(np.uint8)
    if let=='B':
        for extra in range(3):
            if np.mean(np.abs(reset.astype(np.int16)-shared['rgb']),axis=(1,2,3)).max()<=2:break
            for _ in range(48):studio.capture(False)
            total.fill(0)
            for _ in range(reset_samples):total+=studio.capture()
            reset=np.rint(total/reset_samples).astype(np.uint8)
    n=len(links);studio.frame_stamps=[]
    dest=where/let
    dest.mkdir(exist_ok=True)
    clips=[dest/(name+'.mp4') for name in CAMS]
    cmd=[str(FFMPEG),'-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
         '-s','640x480','-r','25','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast',
         '-tune','zerolatency','-threads','1','-qp','16','-pix_fmt','yuv420p','-g','10','-bf','0','-movflags','+faststart']
    ids=[0]+[int(np.flatnonzero(ph==q)[-1]) for q in [1,2,3,5]]
    frames=[];counts=[];reasons=[]
    with contextlib.ExitStack() as stack:
        enc=[stack.enter_context(subprocess.Popen([*cmd,str(p)],stdin=subprocess.PIPE)) for p in clips]
        for t in range(n):
            studio.pose(links[t],item[t])
            rgb=studio.capture()
            values=[masks(m,t==0 and i==0) for i,m in enumerate(studio.seg)]
            counts.append([c for c,_ in values])
            if t==0:
                rgb=reset
                boxes=values[0][1]
                if let=='A':
                    shared['rgb']=rgb.copy()
                    shared['boxes']=boxes
                diff=np.mean(np.abs(rgb.astype(np.int16)-shared['rgb']),axis=(1,2,3))
                if diff.max()>2.:reasons.append('scene_rgb_mismatch')
                if boxes!=shared['boxes']:reasons.append('reset_mask_mismatch')
                if min(counts[0][0])<40:reasons.append('missing_item')
                for bb,p in zip(boxes,layout['poses']):
                    if bb is None:continue
                    center=np.mean(np.array(bb).reshape(2,2),axis=0)
                    lo,hi=np.array(p['box']).reshape(2,2)
                    if (center<lo-5).any() or (center>hi+5).any():reasons.append('wrong_projection')
                if not any(counts[0][0]):raise RuntimeError('Empty instance mapping')
                # Reuse the canonical reset observation only after independent reset validation.
                rgb=shared['rgb']
                Image.fromarray(rgb[0]).save(dest/'reset.png')
            if t<4:
                if let=='A':shared[t]=rgb.copy()
                else:rgb=shared[t]
            if t in ids:frames.append(np.hstack(rgb))
            for proc,arr in zip(enc,rgb):proc.stdin.write(arr.tobytes())
            if t%50==0:print('FRAME',info['episode'],t,n,round(time.monotonic()-start,2),flush=True)
        for proc in enc:proc.stdin.close()
    assert all(proc.returncode==0 for proc in enc)
    stamps=studio.frame_stamps
    assert len(stamps)==n and None not in stamps and min(np.diff(stamps))>0
    Image.fromarray(np.vstack(frames)).resize((960,1200)).save(dest/'preview.jpg',quality=96)
    k=studio.ids.index(info['name']);j=1+info['side'];m=np.array(counts)[:,:,k]
    initial=int(m[:4,0].min());wrist=int(m[(ph==2)|(ph==3),j].max())
    seen=float(np.mean(m[:,0]>20));hh=float(np.median(m[ph==5,0]));hw=float(np.median(m[ph==5,j]))
    if initial<100:reasons.append('not_visible_at_reset')
    if wrist<256:reasons.append('not_visible_during_approach')
    if seen<.60:reasons.append('head_occluded')
    if hh<25 and hw<100:reasons.append('hold_occluded')
    metadata=dict(**studio.scene,stamps=stamps,mask_pixel_count=counts,initial_boxes=boxes)
    (dest/'scene.json').write_text(json.dumps(metadata))
    report=dict(reasons=reasons,frames=n,reset_mean_difference=diff.tolist(),first_pixels=counts[0][0],
                initial_head_pixels=initial,wrist_peak=wrist,head_fraction=seen,hold_head=hh,hold_wrist=hw,
                elapsed_s=time.monotonic()-start,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in clips})
    print('VISION',info['episode'],reasons,initial,wrist,seen,diff,flush=True)
    return report
def record(app,where,meta):
    studio=Studio(app,True)
    shared={}
    try:
        reports=meta['video']={}
        for let in 'AB':
            reports[let]=video(studio,where,meta,let,shared)
            if reports[let]['reasons']:return False
        return True
    finally:studio.close()
