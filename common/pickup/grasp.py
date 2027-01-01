"""Top-down antipodal grasps from exterior support planes of the composed USD collider union."""
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from scipy.spatial import ConvexHull
import json,os,sys,math,time
import numpy as np
OUT=Path(os.environ['OUT'])
ROOT=Path(os.environ['USDROOT'])
CAT={v['id']:v for path in [OUT/'inventory.jsonl',OUT/'ycb_inventory.jsonl'] if path.exists() for v in map(json.loads,path.read_text().splitlines())}
def cloud(p):
    if p.IsA(UsdGeom.Mesh):
        v=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(),float)
    elif p.IsA(UsdGeom.Cube):
        v=np.array([[i,j,k] for i in [-1,1] for j in [-1,1] for k in [-1,1]])*UsdGeom.Cube(p).GetSizeAttr().Get()/2
    elif p.IsA(UsdGeom.Sphere):
        v=unit_sphere*UsdGeom.Sphere(p).GetRadiusAttr().Get()
    elif p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule):
        th=np.arange(48)*np.pi/24
        r=p.GetAttribute('radius').Get()
        h=p.GetAttribute('height').Get()/2
        v=np.concatenate([np.c_[np.cos(th)*r,np.sin(th)*r,np.full_like(th,z)] for z in [-h,h]])
        if p.IsA(UsdGeom.Capsule):
            v=np.concatenate([unit_sphere*r+np.array([0,0,z]) for z in [-h,h]])
        v=np.roll(v, 'XYZ'.index(p.GetAttribute('axis').Get())-2,axis=1)
    else: raise ValueError((p.GetPath(),p.GetTypeName()))
    T=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return v@T[:3,:3]+T[3,:3]
rng=np.random.default_rng(100)
unit_sphere=rng.normal(size=(180,3))
unit_sphere/=np.linalg.norm(unit_sphere,axis=1,keepdims=True)
def extract(a):
    s=Usd.Stage.Open(str(ROOT/a['path']))
    assert a['up']=='Z' and a['units']==1
    parts=[]; com=[]
    for b in a['bodies']:
        pp=s.GetPrimAtPath(b['path'])
        local=UsdPhysics.MassAPI(pp).GetCenterOfMassAttr().Get()
        T=np.asarray(UsdGeom.Xformable(pp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        c=np.array(local)@T[:3,:3]+T[3,:3]
        if not np.isfinite(c).all():c=(np.array(b['bounds'][:3])+np.array(b['bounds'][3:]))*.5
        com.append(c)
        sub=[]
        for p in Usd.PrimRange(pp):
            if not p.HasAPI(UsdPhysics.CollisionAPI):continue
            v=cloud(p)
            if len(v)>3:sub.append(v)
        parts.append(sub)
    com=np.average(com,axis=0,weights=[b['kg'] for b in a['bodies']])
    return parts,com
def grasp(parts,com,bottom):
    # Project every convex constituent into the (tangent, height) contact patch.
    # Intersect parallel rays with its half-spaces. Keep only the two outer contacts.
    solids=[]
    for bi,comp in enumerate(parts):
        for v in comp:
            hull=ConvexHull(v)
            planes=np.unique(hull.equations.round(7),axis=0)
            solids.append((bi,v[hull.vertices],planes))
    vv=np.concatenate([v for i,v,p in solids])
    h=vv[:,2].max()-bottom
    result=[]
    for angle in np.arange(0,180,10):
        axis=np.r_[np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0.]
        tan=np.array([-axis[1],axis[0],0])
        center=tan@com
        # 4 mm lattice, 2.5 mm height samples
        S=np.arange(-12,13)*.004+center
        Z=bottom+np.arange(.003,h+.001,.0025)
        ss,zz=np.meshgrid(S,Z)
        low=np.full_like(ss,1.);high=np.full_like(ss,-1.)
        ng=np.zeros_like(ss);pg=ng.copy(); j0=ng.copy()-1;j1=j0.copy()
        for bi,v,planes in solids:
            p=v@tan
            hit=(ss>=p.min())&(ss<=p.max())&(zz>=v[:,2].min())&(zz<=v[:,2].max())
            if not hit.any():continue
            B=planes[:,:3]@axis
            B[np.abs(B)<1e-8]=0.
            denom=np.where(abs(B)<1e-8,1e-8,B)
            rays=(ss[hit,None]*(planes[:,:3]@tan)+zz[hit,None]*planes[:,2]+planes[:,3])/(-denom)
            hi=np.where(B>=0,rays,1e8)
            lo=np.where(B<0,rays,-1e8)
            top=hi.min(1);bot=lo.max(1)
            ok=top>=bot
            ix=np.nonzero(hit)
            for vals,dist,idx,normal,body,sign in [(top,high,hi.argmin(1),pg,j1,1),(bot,low,lo.argmax(1),ng,j0,-1)]:
                better=ok&((vals-dist[hit])*sign>0)
                pick=(ix[0][better],ix[1][better])
                dist[pick]=vals[better];normal[pick]=sign*B[idx[better]];body[pick]=bi
        for si in range(2,len(S)-2):
            for zi in range(3,len(Z)-2):
                # center of nominal contact patch, 7 mm above fingertip
                z=Z[zi]
                if h+bottom-z>.053:continue
                if high[zi,si]<low[zi,si]: continue
                cut=np.s_[zi-2:zi+3,si-1:si+2]
                up=np.s_[zi-2:,si-2:si+3]
                ln=low[cut];rn=high[cut]; l=ln.min();r=rn.max()
                if not .010<=r-l<=.083:continue
                mid=(l+r)/2
                if max(mid-low[up].min(),high[up].max()-mid)>.0435:continue
                delta=max(l-low[up].min(),high[up].max()-r)
                if delta>.010:continue
                # Contact normals, useful pad area, main body and torque margin.
                good0=(ng[cut]>.87)&(ln<l+.0018)&(j0[cut]==0)
                good1=(pg[cut]>.87)&(rn>r-.0018)&(j1[cut]==0)
                if not good0.any() or not good1.any():continue
                pos=(axis*mid+tan*S[si]);pos[2]=z-.007
                if pos[2]<bottom+.0025:continue
                d=np.linalg.norm((pos-com)[:2])
                score=(good0.sum()+good1.sum())/30-6*d-55*delta-.9*abs(com[2]-z)+.12*(ng[cut].mean()+pg[cut].mean())
                result.append(dict(local=pos.tolist(),yaw=float(np.deg2rad(angle)),width=float(r-l),score=float(score),patch=[int(good0.sum()),int(good1.sum())],edge=float(delta)))
    result.sort(key=lambda r:-r['score'])
    distinct=[]
    for v in result:
        if any(abs(np.sin(v['yaw']-u['yaw']))<.12 and np.linalg.norm(np.subtract(v['local'],u['local']))<.006 for u in distinct):continue
        distinct.append(v)
        if len(distinct)==60:break
    return dict(raw_candidates=len(result),candidates=distinct,com=com.tolist(),surface_count=len(solids))
if __name__=='__main__':
    for name in sys.argv[1:]:
        a=CAT[name]
        print('sampling',name,flush=True)
        t=time.perf_counter()
        try:
            parts,com=extract(a)
            r=grasp(parts,com,a['bounds'][2])
            r['id']=name
            (OUT/'candidates'/f'{name}.json').write_text(json.dumps(r,indent=2))
            print('done',name,round(time.perf_counter()-t,2),r['raw_candidates'],r['candidates'][:1],flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
