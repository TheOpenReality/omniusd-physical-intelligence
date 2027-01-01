"""Read USD metadata without a simulator or a renderer."""
from pxr import Usd, UsdGeom, UsdPhysics
from pathlib import Path
import os,json,sys,concurrent.futures,math,time
root=Path(os.environ['USDROOT'])
out=Path(os.environ['OUT'])
def one(k):
 n=k.split('/')[-1]
 p=root/k/n/'content'/(n+'.usdc')
 info=dict(id=n,path=str(p.relative_to(root)),category=k.split('/')[2])
 try:
  s=Usd.Stage.Open(str(p))
  body=[];meshes=0; nc=0;joints=[]
  units=UsdGeom.GetStageMetersPerUnit(s)
  kg=UsdPhysics.GetStageKilogramsPerUnit(s)
  cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
  def dim(prim):
   r=cache.ComputeWorldBound(prim).ComputeAlignedRange()
   return [round(float(y)*units,6) for v in (r.GetMin(),r.GetMax()) for y in v]
  bb=dim(s.GetDefaultPrim())
  info.update(bounds=bb,mm=[round((bb[i+3]-bb[i])*1000,1) for i in range(3)],units=units,up=UsdGeom.GetStageUpAxis(s))
  if max(info['mm'])>480: return info
  for x in s.Traverse():
   if x.HasAPI(UsdPhysics.RigidBodyAPI):
    mass=UsdPhysics.MassAPI(x).GetMassAttr().Get() or 0
    body.append(dict(path=str(x.GetPath()),kg=round(mass*kg,6),kin=UsdPhysics.RigidBodyAPI(x).GetKinematicEnabledAttr().Get(),bounds=dim(x)))
   if x.IsA(UsdPhysics.Joint):joints.append(x.GetTypeName())
   if x.HasAPI(UsdPhysics.CollisionAPI):nc+=1
   elif x.IsA(UsdGeom.Mesh):meshes+=1
  body.sort(key=lambda b:-b['kg'])
  info.update(bodies=body,kg=round(sum(x['kg'] for x in body),5),joints=joints,colliders=nc,meshes=meshes)
 except Exception as e:info['error']=str(e)[:180]
 return info
if __name__=='__main__':
 m=list(json.loads((root/'manifest.json').read_text()))
 priority='toy_boat_ferry sharpener_can remote_media_flat rubber_eraser_block ink_pad_pocket whiteboard_marker_bullet_flat flashlight_angle_slide toy_train_freight_plastic pen_cup_round_ceramic'.split()
 m.sort(key=lambda k:k.split('/')[-1] not in priority)
 with concurrent.futures.ThreadPoolExecutor(5) as pool, (out/'inventory.jsonl').open('w') as f:
  for i,item in enumerate(pool.map(one,m)):
   print(json.dumps(item),file=f,flush=True)
   if i%50==0: print(i,item['id'])
