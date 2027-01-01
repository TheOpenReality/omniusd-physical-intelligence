"""Independent visual-geometry check on the force-weighted contact centroids.

Uses the visible X5 finger and object meshes only. Collider/hull geometry is
excluded. This is a conservative proxy, not a signed-distance or friction proof.
Run via usd_python from env.sh.
"""
import argparse,sys,os,json,hashlib,functools,time
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics
from scipy.spatial.transform import Rotation as R
import numpy as np
import trimesh
OUT=Path(os.environ['OUT'])
ASSETS={r['id']:r for p in [OUT/'inventory.jsonl',OUT/'ycb_inventory.jsonl'] if p.exists() for r in map(json.loads,p.read_text().splitlines())}
ROOT=Path(os.environ['USDROOT'])
ROBOT=Path(os.environ['ROBOT'])
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def triangles(mesh):
    counts=np.array(mesh.GetFaceVertexCountsAttr().Get(),int)
    index=np.array(mesh.GetFaceVertexIndicesAttr().Get(),int)
    assert len(counts)>0 and counts.min()>=3
    assert counts.sum()==len(index)
    beg=np.r_[0,counts.cumsum()[:-1]]
    faces=np.concatenate([np.stack((beg[counts>j],beg[counts>j]+(j-1),beg[counts>j]+j),axis=1) for j in range(2,counts.max())])
    return index[faces]
def surface(path,body):
    stage=Usd.Stage.Open(str(path))
    anchor=stage.GetPrimAtPath(body)
    assert anchor and anchor.HasAPI(UsdPhysics.RigidBodyAPI)
    xf=UsdGeom.XformCache(Usd.TimeCode.Default())
    inv=np.linalg.inv(np.array(xf.GetLocalToWorldTransform(anchor)))
    groups=[];indices=[];paths=[];extra=[];offset=0
    for node in Usd.PrimRange(anchor,Usd.TraverseInstanceProxies()):
        if not node.IsA(UsdGeom.Gprim):continue
        im=UsdGeom.Imageable(node)
        if im.ComputeVisibility()=='invisible' or im.ComputePurpose() not in ['default','render']:continue
        ancestor=node
        while ancestor!=anchor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):ancestor=ancestor.GetParent()
        if ancestor!=anchor:continue
        if not node.IsA(UsdGeom.Mesh):
            extra.append([str(node.GetPath()),node.GetTypeName()])
            continue
        mesh=UsdGeom.Mesh(node)
        vertices=np.array(mesh.GetPointsAttr().Get(),np.float64)
        matrix=np.array(xf.GetLocalToWorldTransform(node))@inv
        groups.append(vertices@matrix[:3,:3]+matrix[3,:3])
        indices.append(triangles(mesh)+offset)
        paths.append(str(node.GetPath()))
        offset+=len(vertices)
    assert groups,(path,body,extra[:2])
    t=trimesh.Trimesh(vertices=np.concatenate(groups),faces=np.concatenate(indices),process=False)
    return t,dict(visible_meshes=len(groups),triangles=len(t.faces),omitted=extra,body=body,
                  visible_path_sha256=hashlib.sha256(json.dumps(paths).encode()).hexdigest(),source_sha256=digest(path))
@functools.lru_cache(maxsize=1)
def object_model(name):
    a=ASSETS[name]
    return surface(ROOT/a['path'],a['bodies'][0]['path'])
@functools.lru_cache(maxsize=2)
def pad_model(link):
    return surface(ROBOT/'ARX.usd','/X5A/'+link)
def local(q,p):
    return R.from_quat(q[:,3:]).inv().apply(p-q[:,:3])
def nearest(mesh,xyz):
    distance=[]
    for sub in np.array_split(xyz,max(1,(len(xyz)+24)//25)):
        points,dist,_=trimesh.proximity.closest_point(mesh,sub)
        assert np.isfinite(dist).all()
        distance.extend(dist*1000)
    return np.array(distance)
def check(stem,limit=250):
    with np.load(OUT/'raw'/f'{stem}.npz') as d:
        info=json.loads(str(d['info']))
        side=info['side']
        assert limit<=250
        ix=np.linspace(-250,-1,num=limit,dtype=int)
        contact=d['contact_xyz'][ix]
        assert d['contact'][ix,:2].min()>.02
        body=d['item'][ix,0]
        link_poses=d['links'][ix,side]
        names=list(d['link_names'])
        mesh,rec=object_model(info['name'])
        item=[];pads=[]
        for i in range(2):
            link=f'link{i+7}'
            obj_xyz=local(body,contact[:,i])
            finger_xyz=local(link_poses[:,names.index(link)],contact[:,i])
            item.append(nearest(mesh,obj_xyz))
            pads.append(nearest(pad_model(link)[0],finger_xyz))
        obj=np.stack(item);finger=np.stack(pads)
        stats={}
        for key,x in [('item',obj),('finger',finger)]:
            stats[key+'_max_mm']=float(x.max())
            stats[key+'_p95_mm']=float(np.percentile(x,95))
            stats[key+'_median_mm']=float(np.median(x))
        fail=[]
        if obj.max()>3:fail.append('centroid_far_from_visible_object')
        if finger.max()>1.5:fail.append('centroid_far_from_finger')
        out=dict(stem=stem,name=info['name'],passed=not fail,reasons=fail,
             samples_per_finger=limit,visible_model=rec,**stats,
             per_finger_item_mm=obj.tolist(),per_finger_pad_mm=finger.tolist(),
             raw_sha256=digest(OUT/'raw'/f'{stem}.npz'))
        return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('patterns',nargs='*')
    p.add_argument('--file',type=Path)
    p.add_argument('--samples',type=int,default=250)
    p.add_argument('--skip',action='store_true')
    args=p.parse_args()
    items=set()
    for pat in args.patterns:
        for path in (OUT/'audit').glob('raw_'+pat+'.json'):
            r=json.loads(path.read_text())
            if r['control']=='regular' and r['passed']:items.add(r['stem'])
    if args.file:items.update(json.loads(args.file.read_text()))
    def key(s):return (json.loads((OUT/'audit'/f'raw_{s}.json').read_text())['name'],s)
    count=passed=0
    for stem in sorted(items,key=key):
        target=OUT/'audit'/f'surface_{stem}.json'
        if args.skip and target.is_file() and json.loads(target.read_text())['samples_per_finger']==args.samples:continue
        t=time.monotonic()
        rec=check(stem,args.samples)
        if args.samples==250:
            tmp=target.with_suffix('.partial')
            tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(target)
        count+=1;passed+=int(rec['passed'])
        print(stem,rec['name'],round(rec['item_max_mm'],3),round(rec['finger_max_mm'],3),rec['reasons'],round(time.monotonic()-t,2),flush=True)
    print('visual surface',passed,'/',count)
