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
def mask_metrics(ann,debug=False):
    d=ann.get_data()
    if not isinstance(d,dict):
        raise ValueError(f'Expected instance IDs, received {type(d)}')
    lookup=d['info']['idToLabels']
    if debug:print('SEG',list(d['info']),str(lookup)[:300],len(lookup),flush=True)
    ids=[int(k) for k,v in lookup.items() if '/World/Item/' in str(v)]
    seg=d['data'].reshape(480,640)
    if not ids:return [0,-1,-1,-1,-1,-1.,-1.]
    alpha=np.isin(seg,ids)
    y,x=np.where(alpha)
    if not len(x):return [0,-1,-1,-1,-1,-1.,-1.]
    return [len(x),int(x.min()),int(y.min()),int(x.max()),int(y.max()),float(x.mean()),float(y.mean())]
class Studio:
 def __init__(self,app,qa=True):
    assert zero_delay_active()
    self.app=app
    self.timeline=omni.timeline.get_timeline_interface()
    self.timeline.stop()
    cfg=carb.settings.get_settings()
    for key,v in {'/rtx/post/aa/op':0,'/rtx/post/motionblur/enabled':False,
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
 def setup(self,info,names,paths):
    s=self.s
    # Never remove and replace a referenced item within a live RTX stage.
    # Instance proxies from the old item can survive USD removal on screen.
    assert self.objname is None or self.objname==info['name']
    if self.ops is None:
        self.names=list(names)
        self.ops=[[measured(s,arm+'/'+str(n)) for n in names] for arm in self.robots]
    assert list(names)==self.names
    self.sensor=self.names.index('camera')
    seed=info['seed']+90123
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
    new=info['name']!=self.objname
    if new:
        ref=ROOT/ASSETS[info['name']]['path']
        UsdGeom.Xform.Define(s,'/World/Item')
        obj=s.DefinePrim('/World/Item/Object')
        obj.GetReferences().AddReference(str(ref))
        self.parts=[measured(s,str(path)) for path in paths]
        self.objname=info['name']
    self.scene['isolated_asset']=self.objname
    return new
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
def episode(studio,stem,debug=False,preview=False):
    from PIL import Image
    start=time.perf_counter()
    with np.load(OUT/'raw'/f'{stem}.npz') as d:
        links=matrices(d['links'][:-1:10]);item=matrices(d['item'][:-1:10])
        info=json.loads(str(d['info']))
        names=d['link_names'];paths=d['paths'];phase=d['phase']
    print('STUDIO',stem,len(links),info['name'],flush=True)
    new=studio.setup(info,names,paths)
    studio.pose(links[0],item[0])
    for _ in range(20 if new else 4):studio.capture(False)
    for _ in range(240):
        if not omni.usd.get_context().get_stage_loading_status()[2]:break
        studio.capture(False)
    for _ in range(4):studio.capture(False)
    print('WARM',time.perf_counter()-start,dispatcher_time(),flush=True)
    studio.frame_stamps=[]
    n=len(links)
    dest=OUT/'video'/stem
    dest.mkdir(exist_ok=True)
    ids=[0, int(np.nonzero(phase==2)[0][0]), int(np.nonzero(phase==3)[0][-1]), n-1]
    frames=ids if preview else list(range(n))
    clips=[dest/(name+'.mp4') for name in CAMS]
    temp=[p.with_suffix('.part.mp4') for p in clips]
    cmd=[str(FFMPEG),'-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
         '-s','640x480','-r','25','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast',
         '-threads','1','-crf','16','-pix_fmt','yuv420p','-g','10','-bf','0','-movflags','+faststart']
    examples=[];masks=[]
    with contextlib.ExitStack() as stack:
        enc=[] if preview else [stack.enter_context(subprocess.Popen([*cmd,str(p)],stdin=subprocess.PIPE)) for p in temp]
        for t in frames:
            studio.pose(links[t],item[t])
            rgb=studio.capture()
            masks.append([mask_metrics(m,debug and t==0) for m in studio.seg])
            if t in ids:examples.append(np.hstack(rgb))
            if debug and t in ids:print('MASK',t,masks[-1],flush=True)
            if debug and (t%30==0 or t in ids):
                print('FRAME',t,studio.frame_stamps[-1],rgb.mean((1,2)).round(1).tolist(),round(time.perf_counter()-start,2),flush=True)
            for p,im in zip(enc,rgb):p.stdin.write(im.tobytes())
        for p in enc:p.stdin.close()
    img=Image.fromarray(np.vstack(examples))
    img.resize((1152,1152)).save(dest/'preview.jpg',quality=94)
    if not preview:
        assert all(p.returncode==0 for p in enc)
        for p,q in zip(temp,clips):p.replace(q)
        (dest/'scene.json').write_text(json.dumps(dict(**studio.scene,stamps=studio.frame_stamps,
                masks=masks,elapsed=time.perf_counter()-start,raw_sha256=hashlib.file_digest((OUT/'raw'/f'{stem}.npz').open('rb'),'sha256').hexdigest(),
                render_sha256=studio.digest),indent=2))
    print('RENDERED',stem,len(frames),round(time.perf_counter()-start,2),'stamps',studio.frame_stamps[:3],len(set(studio.frame_stamps)),flush=True)
def run(app,req):
    groups={}
    for stem in req['trials']:
        with np.load(OUT/'raw'/f'{stem}.npz') as raw:
            groups.setdefault(json.loads(str(raw['info']))['name'],[]).append(stem)
    for asset,stems in groups.items():
        print('ISOLATED_STAGE',asset,len(stems),flush=True)
        s=Studio(app,req.get('qa',True))
        s.digest=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('surfaces.py').read_bytes()).hexdigest()
        try:
            for stem in stems:
                try:episode(s,stem,req.get('debug'),req.get('test_setup'))
                except Exception:
                    print('ABORT',stem,flush=True)
                    traceback.print_exc()
        finally:s.close()
