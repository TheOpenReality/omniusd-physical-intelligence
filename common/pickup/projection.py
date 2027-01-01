"""Check target mask bounds against all measured object parts in three cameras.

The check handles arbitrary occlusion. Each visible pixel of the object must
fall inside the projection of an enclosing volume. This catches stale RTX
instances outside it. A retained pixel inside the envelope is not ruled out.
Only extracting local bounds needs USD. The recheck uses NumPy and SciPy.
"""
from pathlib import Path
import argparse
import functools
import hashlib
import itertools
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation

TOLERANCE=2.


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def transform(position):
    t=np.zeros((*position.shape[:-1],4,4))
    t[...,3,3]=1
    t[...,:3,3]=position[...,:3]
    t[...,:3,:3]=Rotation.from_quat(position[...,3:].reshape(-1,4)).as_matrix().reshape(*position.shape[:-1],3,3)
    return t


@functools.lru_cache(maxsize=None)
def boxes_for(name):
    from pxr import Usd,UsdGeom
    from surface_check import ASSETS,ROOT
    item=ASSETS[name]
    path=ROOT/item['path']
    stage=Usd.Stage.Open(str(path))
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
    prefix=str(stage.GetDefaultPrim().GetPath())
    parts={}
    for field in item['bodies']:
        prim=stage.GetPrimAtPath(field['path'])
        assert prim and (field['path']==prefix or field['path'].startswith(prefix+'/'))
        r=cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        assert not r.IsEmpty(),(name,field['path'])
        b=np.array([r.GetMin(),r.GetMax()],dtype=float)
        assert b.shape==(2,3) and np.isfinite(b).all() and (b[1]>=b[0]).all()
        parts['/World/Item/Object'+field['path'][len(prefix):]]=b.tolist()
    return dict(asset=name,source_sha256=sha(path),parts=parts)


def verify(d,rec,bounds,frames=None):
    name=json.loads(str(d['info']))['name']
    assert name==bounds['asset']
    assert set(map(str,d['paths']))==set(bounds['parts'])
    boxes=np.array([bounds['parts'][str(path)] for path in d['paths']])
    assert np.isfinite(boxes).all() and (boxes[:,1]>=boxes[:,0]).all()
    corners=np.where(np.array(list(itertools.product((0,1),repeat=3)))[None,:,:],
                     boxes[:,1:2,:],boxes[:,:1,:])
    steps=np.arange(0,len(d['item'])-1,10) if frames is None else np.asarray(frames)*10
    item=transform(d['item'][steps])
    world=(item[...,:3,:3]@corners.transpose(0,2,1)+item[...,:3,3:4]).transpose(0,1,3,2)
    world=world.reshape(len(world),-1,3)
    links=d['links'][steps,:,list(d['link_names']).index('camera')]
    wrist=transform(links)@np.array(rec['wrist'])
    head=np.broadcast_to(np.array(rec['head']),(len(wrist),1,4,4))
    cams=np.concatenate([head,wrist],axis=1)
    local=(world[:,None]-cams[:,:,None,:3,3])@cams[:,:,:3,:3]
    depth=-local[...,2]
    focal=np.array(rec['focal_lengths'])*640/np.array(rec['apertures'])
    # Include the intersections of the box edges with the 5 mm near plane.
    # Bounding boxes for a camera behind the object have no image.
    near=(depth.min(axis=2)<=.005)
    uv=(local[...,:2]*[1.,-1.]/np.maximum(depth,.005)[...,None])*focal[None,:,None,None]+[319.5,239.5]
    lo=uv.min(axis=2);hi=uv.max(axis=2)
    m=np.asarray(rec['masks'],dtype=float)
    assert m.shape==(len(links),3,7) and np.isfinite(m).all()
    visible=m[:,:,0]>0
    assert np.all(m[:,:,1:][~visible]==-1)
    assert np.all((m[:,:,1:3][visible]>=0)&(m[:,:,3:5][visible]<[640,480]))
    assert np.all(m[:,:,1:3][visible]<=m[:,:,3:5][visible])
    edges=np.array([(j,j^(1<<axis)) for j in range(8) for axis in range(3) if not j&(1<<axis)])
    for f,c in np.argwhere(near&visible):
        points=local[f,c].reshape(-1,8,3)
        a,b=points[:,edges[:,0]],points[:,edges[:,1]]
        cut=(a[:,:,2]<-.005)!=(b[:,:,2]<-.005)
        a,b=a[cut],b[cut]
        t=(-.005-a[:,2])/(b[:,2]-a[:,2])
        points=np.concatenate([points[points[:,:,2]<=-.005],a+(b-a)*t[:,None]])
        if not len(points):
            # A nonempty mask behind the camera is inconsistent.
            lo[f,c]=[640,480];hi[f,c]=[-1,-1]
            continue
        xy=(points[:,:2]*[1.,-1.]/-points[:,2:3])*focal[c]+[319.5,239.5]
        lo[f,c]=xy.min(axis=0);hi[f,c]=xy.max(axis=0)
    exceed=np.maximum(lo-m[:,:,1:3],m[:,:,3:5]-hi).max(axis=2)
    err=np.where(visible,np.maximum(exceed,0),0)
    outside=err>TOLERANCE
    assert visible[:,0].any()
    return dict(frames=len(links),views=int(m.shape[0]*3),visible=int(visible.sum()),
                near_visible=int((near&visible).sum()),near_total=int(near.sum()),
                tested=int(visible.sum()),max_outside_px=float(np.max(err)),
                affected_views=int(outside.sum()),affected_frames=int(outside.any(axis=1).sum()),
                worst_frame_cam=list(map(int,np.unravel_index(err.argmax(),err.shape))),
                max_by_camera_px=err.max(axis=0).tolist(),tolerance_px=TOLERANCE)


def audit(group,video,output,isolated,partial):
    root=Path(os.environ['OUT'])
    sel=read(root/(group+'.json'))
    records=[];bounds={}
    for j,stem in enumerate(sel):
        scene=video/stem/'scene.json'
        if partial and not scene.exists():continue
        rec=read(scene)
        data=root/'raw'/(stem+'.npz')
        assert rec['raw_sha256']==sha(data)
        with np.load(data) as f:
            name=json.loads(str(f['info']))['name']
            b=boxes_for(name)
            bounds[name]=b
            row=verify(f,rec,b)
        row.update(episode=j,stem=stem,asset=name,scene_sha256=sha(scene),isolated=rec.get('isolated_asset')==name)
        if row['affected_views']:print('outside',j,stem,row['affected_views'],round(row['max_outside_px'],2),flush=True)
        records.append(row)
    assert records
    summary={k:sum(r[k] for r in records) for k in ('frames','views','visible','tested','near_visible','near_total','affected_views','affected_frames')}
    summary.update(episodes=len(records),assets=len(bounds),isolated_assets=sum(r['isolated'] for r in records),
                   affected_episodes=sum(r['affected_views']>0 for r in records),
                   max_outside_px=max(r['max_outside_px'] for r in records))
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(group=group,summary=summary,bounds=bounds,records=records),allow_nan=False,indent=2))
    tmp.replace(output)
    print(group,summary,flush=True)
    if isolated:
        assert all(r['isolated'] for r in records)
        assert not summary['affected_views'] and summary['visible']==summary['tested']


if __name__=='__main__':
    root=Path(os.environ['OUT'])
    parser=argparse.ArgumentParser()
    parser.add_argument('group')
    parser.add_argument('output',type=Path)
    parser.add_argument('--video',type=Path,default=root/'video')
    parser.add_argument('--isolated',action='store_true')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    audit(args.group,args.video,args.output,args.isolated,args.partial)
