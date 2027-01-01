"""Check the very first head frame against a CPU raster of the actual asset.

This detects a smaller object or a stale, differently shaped render *inside*
an otherwise valid 3D projection envelope. Renderer masks have only seven
summary fields. The comparisons do not measure pixel IoU or color agreement.
"""
import ctypes
import functools
import json
import os
import subprocess
import tempfile
import argparse
from pathlib import Path
import numpy as np
from projection import read,sha,transform

GEN=Path(__file__).resolve().parent
OUT=Path(os.environ.get('OUT',GEN))


@functools.lru_cache(maxsize=1)
def rasterizer():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'raster.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(GEN/'raster.cpp'),'-o',str(path)],check=True)
        lib=ctypes.CDLL(str(path))
        arr=np.ctypeslib.ndpointer
        fp=arr(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
        lib.front.argtypes=[fp,fp,arr(dtype=np.int32,ndim=2,flags='C_CONTIGUOUS'),ctypes.c_int]
        lib.front.restype=None
        return lib


@functools.lru_cache(maxsize=32)
def geometry(path,body):
    from surface_check import surface
    mesh,info=surface(path,body)
    v=np.ascontiguousarray(mesh.vertices,dtype=np.float64)
    faces=np.ascontiguousarray(mesh.faces,dtype=np.int32)
    assert np.isfinite(v).all() and faces.shape[1:]==(3,) and v.shape[1:]==(3,)
    assert faces.min()>=0 and faces.max()<len(v)
    return v,faces,info['omitted']


def draw(depth,camera,pose,geo,focal):
    vertices,faces,omitted=geo
    tf=camera@pose
    xyz=vertices@tf[:3,:3].T+tf[:3,3]
    projected=np.empty_like(xyz)
    z=-xyz[:,2]
    projected[:,2]=np.where(z>.005,1./np.maximum(z,.005),0)
    projected[:,:2]=xyz[:,:2]*[focal,-focal]*projected[:,2:3]+[319.5,239.5]
    assert np.isfinite(projected).all() and np.max(np.abs(projected))<1.e7
    rasterizer().front(depth,projected,faces,len(faces))
    return len(omitted)


@functools.lru_cache(maxsize=4)
def robot_depth(arm_bytes,names,mat,focal):
    from surface_check import ROBOT
    poses=np.frombuffer(arm_bytes,dtype=np.float64).reshape(2,len(names),4,4)
    camera=np.array(mat).reshape(4,4)
    depth=np.zeros((480,640))
    for arm in poses:
        for pose,name in zip(arm,names,strict=True):
            omitted=draw(depth,camera,pose,geometry(ROBOT/'ARX.usd','/X5A/'+name),focal)
            assert not omitted
    return depth


def predict(d,rec):
    from surface_check import ROOT,ASSETS
    asset=ASSETS[json.loads(str(d['info']))['name']]
    camera=np.linalg.inv(np.array(rec['head']))
    focal=640*rec['focal_lengths'][0]/rec['apertures'][0]
    arms=transform(d['links'][0])
    robot=robot_depth(arms.tobytes(),tuple(d['link_names']),tuple(camera.ravel()),focal)
    depth=np.zeros_like(robot);omitted=0
    for part,pose in zip(asset['bodies'],transform(d['item'][0]),strict=True):
        geo=geometry(ROOT/asset['path'],part['path'])
        omitted+=draw(depth,camera,pose,geo,focal)
    y,x=np.nonzero(depth>robot)
    assert len(x)
    return [len(x),int(x.min()),int(y.min()),int(x.max()),int(y.max()),float(x.mean()),float(y.mean())],omitted


def compare(pred,actual):
    diff=np.abs(np.array(pred)-actual)
    ratio=diff[0]/pred[0]
    bounds=diff[1:5].max()
    center=np.linalg.norm(diff[5:7])
    return dict(area_delta_fraction=float(ratio),box_delta_px=float(bounds),centroid_delta_px=float(center),
                flagged=bool(ratio>.05 or bounds>2 or center>1.2))


def ycb_reference():
    """Build references only for the initial, motionless head-camera observation.

    These are for offline audit after rollouts. No object data goes to the model.
    """
    from projection import boxes_for
    rec=read(OUT/'video'/'target_00_000_r0'/'scene.json')
    assert rec['isolated_asset']=='ycb_009_gelatin_box'
    boxes={}
    frames={}
    for suite in ['target','test']:
        for item in read(OUT/'plan'/(suite+'_0_0_0.json')):
            name=item['name'];stem=item['stem']
            if name not in boxes:boxes[name]=boxes_for(name)
            with np.load(OUT/'raw'/(stem+'.npz')) as d:
                assert json.loads(str(d['info']))['name']==name
                pred,omitted=predict(d,rec)
                assert not omitted
                frames[stem]=dict(name=name,expected=pred,xyz=d['item'][0,:,:3].tolist())
    assert len(frames)==160 and len(boxes)==8
    for k,v in [('ycb_bounds',boxes),('ycb_initial',frames)]:
        file=OUT/'ledgers'/(k+'.json')
        if file.exists():assert read(file)==v
        else:file.write_text(json.dumps(v,indent=2,allow_nan=False))
    print('YCB reset geometry',len(frames),'layouts',len(boxes),'IDs')


def check_camera(d,rec,stem):
    """Offline QC on the exact poses and masks saved at policy query ticks."""
    from projection import verify as project
    meta=json.loads(str(d['info']))
    assert rec['isolated_asset']==meta['name']
    rec=dict(rec,masks=d['query_masks'])
    bound=read(OUT/'ledgers'/'ycb_bounds.json')[meta['name']]
    projected=project(d,rec,bound,d['queries'])
    assert projected['affected_views']==0,(stem,projected)
    expected=read(OUT/'ledgers'/'ycb_initial.json')[stem]
    assert meta['name']==expected['name']
    assert np.allclose(expected['xyz'],d['item'][0,:,:3],atol=5e-5,rtol=0)
    first=compare(expected['expected'],d['query_masks'][0,0])
    assert not first['flagged'],(stem,first)
    return dict(projected=projected,initial=first)


def run(group,dest,video,partial):
    records=[]
    ids=read(OUT/(group+'.json'))
    def name(stem):
        with np.load(OUT/'raw'/(stem+'.npz')) as f:return json.loads(str(f['info']))['name']
    for i,stem in sorted(enumerate(ids),key=lambda t:name(t[1])):
        file=video/stem/'scene.json'
        if partial and not file.exists():continue
        rec=read(file)
        with np.load(OUT/'raw'/(stem+'.npz')) as d:
            obj=json.loads(str(d['info']))['name']
            pred,omitted=predict(d,rec)
            actual=rec['masks'][0][0]
            row=dict(episode=i,stem=stem,asset=obj,expected=pred,actual=actual,
                     omitted_primitives=omitted,scene_sha256=sha(file),**compare(pred,actual))
        records.append(row)
        if row['flagged'] or omitted:print('inspect',stem,obj,omitted,pred[:5],actual[:5],flush=True)
    records.sort(key=lambda r:r['episode'])
    assert records
    summary={k:max(r[k] for r in records) for k in ('area_delta_fraction','box_delta_px','centroid_delta_px')}
    summary.update(episodes=len(records),flagged=sum(r['flagged'] for r in records),
                   with_omissions=sum(r['omitted_primitives']>0 for r in records))
    print(group,summary,flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(dict(summary=summary,rows=records),indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group')
    p.add_argument('output',type=Path,nargs='?')
    p.add_argument('--video',type=Path,default=OUT/'video')
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    if a.group=='ycb_reference':ycb_reference()
    else:
        assert a.output
        run(a.group,a.output,a.video,a.partial)
