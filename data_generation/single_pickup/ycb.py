"""YCB Google 16k textured meshes, original scale and table-2 masses with single convex proxies.
The open cup is limited to exterior pinches. No YCB object is counted as TheOmniUSD data.
"""
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Vt,Gf
from pathlib import Path
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
import numpy as np,os,json,shutil
OUT=Path(os.environ['OUT'])
CACHE=Path(os.environ['BASE'])/'cache/ycb'
SUITE=json.loads(Path(__file__).with_name('ycb_suite.json').read_text())
def read(n):
    lines=(CACHE/n/'textured.obj').read_text().splitlines()
    sel=lambda flag:np.array([s.split()[1:] for s in lines if s.startswith(flag+' ')],float)
    v=sel('v');uv=sel('vt')
    f=np.array([[e.split('/') for e in s.split()[1:]] for s in lines if s.startswith('f ')],np.int32)-1
    return v,f[:,:,0],uv[f[:,:,1].ravel(),:2]
def simplify(v):
    # Deterministic extremal samples from the scan, keeping under the PhysX hull limit.
    i=np.arange(116);z=(i+.5)/58-1.
    a=(np.sqrt(5)-1)*np.pi*i
    dirs=np.c_[np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z]
    dirs=np.vstack([dirs,np.eye(3),-np.eye(3)])
    ids=np.unique((v@dirs.T).argmax(0))
    return ids
def convex(p):
    hull=ConvexHull(p)
    faces=hull.simplices.copy()
    a,b,c=p[faces].transpose(1,0,2)
    flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
    faces[flip]=faces[flip,::-1]
    v=np.einsum('ij,ij->i',np.cross(b-a,c-a),a)
    v[flip]*=-1
    cen=((a+b+c)*v[:,None]).sum(0)/(4*v.sum())
    return faces,cen,hull
def stable(v,n):
    v=v-v.mean(0)
    if n=='009_gelatin_box':
        # Stand the carton on a narrow face with its longest edge horizontal.
        axis=np.linalg.eigh(np.cov(v[:,:2].T))[1][:,1]
        v=R.from_euler('z',-np.arctan2(axis[1],axis[0])).apply(v)
        v=R.from_euler('x',np.pi/2).apply(v)
    ids=simplify(v)
    f,cen,h=convex(v[ids])
    v-=cen
    # Rest on a support triangle containing the projected center of mass.
    candidates=[]
    for face,eq in zip(f,h.equations):
        normal=eq[:3]
        if normal[2]>-.5:continue
        rot=R.align_vectors(np.array([0.,0.,-1.]),normal)[0]
        pts=rot.apply(v[ids][face])
        weights=np.linalg.solve(np.vstack((pts[:,:2].T,np.ones(3))),[0,0,1])
        if min(weights)>-1e-6:candidates.append((-normal[2],rot))
    rot=max(candidates,key=lambda x:x[0])[1]
    v=rot.apply(v);v[:,2]-=v[ids,2].min()
    return v,v[ids],f
def geom(s,name,v,f):
    m=UsdGeom.Mesh.Define(s,name)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,'f')))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(),'i')))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,'i')))
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([v.min(0),v.max(0)]).astype('f')))
    return m
def convert(n):
    kg=SUITE['mass_g'][n]*.001
    v,f,uv=read(n)
    v,hv,hf=stable(v,n)
    root=OUT/'ycb'/n
    root.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(CACHE/n/'texture_map.png',root/'texture_map.png')
    path=root/(n+'.usdc')
    s=Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(s,1.)
    UsdPhysics.SetStageKilogramsPerUnit(s,1.)
    UsdGeom.SetStageUpAxis(s,'Z')
    s.SetDefaultPrim(UsdGeom.Xform.Define(s,'/YCB').GetPrim())
    b=UsdGeom.Xform.Define(s,'/YCB/Body').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(b)
    UsdPhysics.MassAPI.Apply(b).CreateMassAttr(kg)
    m=geom(s,'/YCB/Body/Surface',v,f)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying').Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv,'f')))
    mat=UsdShade.Material.Define(s,'/YCB/SurfaceMaterial')
    def shader(tag,kind):
        sh=UsdShade.Shader.Define(s,'/YCB/SurfaceMaterial/'+tag)
        sh.CreateIdAttr(kind)
        return sh
    ty=Sdf.ValueTypeNames
    readuv=shader('UV','UsdPrimvarReader_float2')
    readuv.CreateInput('varname',ty.Token).Set('st')
    tex=shader('Texture','UsdUVTexture')
    tex.CreateInput('file',ty.Asset).Set(Sdf.AssetPath('./texture_map.png'))
    tex.CreateInput('sourceColorSpace',ty.Token).Set('sRGB')
    tex.CreateInput('st',ty.Float2).ConnectToSource(readuv.CreateOutput('result',ty.Float2))
    pbr=shader('PBR','UsdPreviewSurface')
    pbr.CreateInput('diffuseColor',ty.Color3f).ConnectToSource(tex.CreateOutput('rgb',ty.Float3))
    pbr.CreateInput('roughness',ty.Float).Set(.52)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput('surface',ty.Token))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    coll=geom(s,'/YCB/Body/Collider',hv,hf)
    coll.CreatePurposeAttr('guide')
    coll.CreateVisibilityAttr('invisible')
    UsdPhysics.CollisionAPI.Apply(coll.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(coll.GetPrim()).CreateApproximationAttr('convexHull')
    s.GetRootLayer().Save()
    lo=hv.min(0);hi=hv.max(0);bounds=np.r_[lo,hi].tolist()
    ident='ycb_'+n
    return dict(id=ident,category='YCB',path=str(path),kg=kg,units=1.,up='Z',
                split='target' if n in SUITE['target'] else 'test',mm=((hi-lo)*1000).round(3).tolist(),
                bodies=[dict(path='/YCB/Body',kg=kg,kin=False,bounds=bounds)],bounds=bounds,
                vertices=len(hv),visual_hull_delta_mm=(1000*np.r_[v.min(0)-lo,v.max(0)-hi]).round(3).tolist())
if __name__=='__main__':
    rows=[]
    for name in SUITE['target']+SUITE['test']:
        rec=convert(name)
        rows.append(rec)
        print(name,rec['mm'],rec['visual_hull_delta_mm'],flush=True)
    (OUT/'ycb_inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    shutil.copyfile(CACHE/'sources.json',OUT/'ycb/sources.json')
