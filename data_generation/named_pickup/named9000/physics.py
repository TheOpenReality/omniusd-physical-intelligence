"""Isaac Sim PhysX (Kit can override the USD backend), recorded joint targets at 25 Hz. One fresh stage per trial."""
from pathlib import Path
import json, os, sys, time, math, gc
import numpy as np
import omni.physx, omni.physics.tensors as tensors
from pxr import Usd, UsdGeom, UsdUtils, UsdPhysics, PhysxSchema, Gf, Sdf, UsdShade, UsdLux, PhysicsSchemaTools
from scipy.spatial.transform import Rotation as R

OUT=Path(os.environ['OUT'])
ROBOT=Path(os.environ['ROBOT'])
ROOT=Path(os.environ['USDROOT'])
ASSETS={x['id']:x for path in [OUT/'inventory.jsonl',OUT/'ycb_inventory.jsonl'] if path.exists() for x in map(json.loads,path.read_text().splitlines())}
DEV='toy_boat_ferry'
DT=.004
SUB=10
ARMS=['/World/Left','/World/Right']
def trans(p,pos,yaw=0):
    op=UsdGeom.Xformable(p)
    op.ClearXformOpOrder()
    op.AddTranslateOp(opSuffix='initial').Set(Gf.Vec3d(*map(float,pos)))
    op.AddRotateZOp(opSuffix='initial').Set(float(yaw*180/np.pi))
def table(s):
    c=UsdGeom.Cube.Define(s,'/World/Table')
    c.CreateSizeAttr(1.)
    c.AddTranslateOp().Set(Gf.Vec3d(0.,0.,-.022))
    c.AddScaleOp().Set(Gf.Vec3f(1.44,1.1,.044))
    c.CreateDisplayColorAttr([(.5,.4,.32)])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim()).CreateContactOffsetAttr(.0008)
def import_asset(s,a,root):
    ref=ROOT/a['path']
    lay=ref.parent/'runnables/physics/physx.usda'
    p=UsdGeom.Xform.Define(s,root).GetPrim()
    obj=s.DefinePrim(root+'/Object')
    if lay.exists():obj.GetReferences().AddReference(str(lay))
    obj.GetReferences().AddReference(str(ref))
    return p
def setup(layout):
    s=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(s,1.)
    UsdPhysics.SetStageKilogramsPerUnit(s,1.)
    UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    w=UsdGeom.Xform.Define(s,'/World')
    s.SetDefaultPrim(w.GetPrim())
    scene=UsdPhysics.Scene.Define(s,'/World/Physics')
    scene.CreateGravityDirectionAttr((0.,0.,-1.))
    scene.CreateGravityMagnitudeAttr(9.81)
    ph=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    ph.CreateEnableGPUDynamicsAttr(False)
    ph.CreateBroadphaseTypeAttr('MBP')
    ph.CreateSolverTypeAttr('TGS')
    ph.CreateTimeStepsPerSecondAttr(round(1./DT))
    ph.CreateEnableEnhancedDeterminismAttr(True)
    table(s)
    for ix,arm in enumerate(ARMS):
        robot=s.DefinePrim(arm)
        robot.GetReferences().AddReference(str(ROBOT/'ARX.usd'))
        trans(robot,[-.3+.6*ix,-.45,0],np.pi/2)
        base=s.GetPrimAtPath(arm+'/base_link')
        if not base:raise ValueError('No X5 rigid base')
        ja=UsdPhysics.FixedJoint.Define(s,arm+'/base_link/fix')
        ja.CreateBody1Rel().SetTargets([base.GetPath()])
        ja.CreateLocalPos0Attr(Gf.Vec3f(-.3+.6*ix,-.45,0.))
        ja.CreateLocalRot0Attr(Gf.Quatf(0.70710678,0.,0.,0.70710678))
        art=PhysxSchema.PhysxArticulationAPI.Apply(base)
        art.CreateSolverPositionIterationCountAttr(16)
        art.CreateSolverVelocityIterationCountAttr(4)
        art.CreateEnabledSelfCollisionsAttr(True)
        art.CreateSleepThresholdAttr(0.0)
        for link in Usd.PrimRange(robot,Usd.TraverseInstanceProxies()):
            if link.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateDisableGravityAttr(True)
                PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr(0.)
            if link.HasAPI(UsdPhysics.CollisionAPI) and not link.IsInstanceProxy():
                PhysxSchema.PhysxCollisionAPI.Apply(link).CreateContactOffsetAttr(.0008)
        for j in range(1,9):
            jp=s.GetPrimAtPath(arm+'/joints/joint'+str(j))
            d=UsdPhysics.DriveAPI.Get(jp,'angular' if j<=6 else 'linear')
            d.CreateStiffnessAttr(4400*math.pi/180 if j<=6 else 2300.)
            d.CreateDampingAttr(40*math.pi/180 if j<=6 else 100.)
            d.CreateTargetPositionAttr(0. if j<=6 else .044)
            d.CreateMaxForceAttr(100.)
            jd=PhysxSchema.PhysxJointAPI.Apply(jp)
            if j<=6:
                jd.CreateArmatureAttr(.01)
                jd.CreateMaxJointVelocityAttr(5.*180./math.pi)
    paths,owner=[],[]
    for j,pose in enumerate(layout['poses']):
        a=ASSETS[pose['name']]
        group=add_object(s,a,pose['xy'],pose['angle'],f'/World/Item{j:02d}')
        paths+=group
        owner+=[a['id']]*len(group)
    assert len(set(owner))==10 and len(paths)==len(set(paths))
    return s,paths,owner

def add_object(s,a,xy,angle,root,awake=True):
    p=import_asset(s,a,root)
    trans(p,[*xy,.001-a['bounds'][2]],angle)
    bodies=[]
    for info in a['bodies']:
        path=root+'/Object'+info['path'][info['path'].index('/',1):] if '/' in info['path'][1:] else root+'/Object'
        b=s.GetPrimAtPath(path)
        assert b and b.HasAPI(UsdPhysics.RigidBodyAPI) and not info['kin'],(b,path)
        PhysxSchema.PhysxContactReportAPI.Apply(b).CreateThresholdAttr(0.)
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(b)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateSolverPositionIterationCountAttr(16)
        rb.CreateSolverVelocityIterationCountAttr(4)
        assert not rb.GetDisableGravityAttr().Get()
        bodies.append(path)
    if awake:
        # Per-link sleep settings alone do not disable sleeping of PhysX articulations.
        for node in Usd.PrimRange(s.GetPrimAtPath(root+'/Object')):
            if node.HasAPI(UsdPhysics.ArticulationRootAPI) or node.HasAPI(PhysxSchema.PhysxArticulationAPI):
                PhysxSchema.PhysxArticulationAPI.Apply(node).CreateSleepThresholdAttr(0.0)
    return bodies

def trial(layout,info,actions,phase,debug=False):
    start=time.perf_counter()
    px=omni.physx.get_physx_interface()
    px.overwrite_gpu_setting(0)
    assert px.get_overwrite_gpu_setting()==0
    stage,paths,owner=setup(layout)
    by_path=dict(zip(paths,owner))
    target=info['name']
    assert target in owner
    print('SCENE',info['episode'],len(paths),'bodies',flush=True)
    cache=UsdUtils.StageCache.Get()
    sid=cache.Insert(stage)
    manager=omni.physx.get_physx_simulation_interface()
    sub=None
    try:
        manager.attach_stage(sid.ToLongInt())
        if debug:print("attach",time.perf_counter()-start,flush=True)
        manager.simulate(DT,0.0)
        manager.fetch_results()
        if debug:print('first step',time.perf_counter()-start,flush=True)
        sim=tensors.create_simulation_view('numpy',sid.ToLongInt())
        arm=sim.create_articulation_view('/World/*/base_link')
        assert arm.count==2 and list(arm.prim_paths)==[x+'/base_link' for x in ARMS],arm.prim_paths
        assert list(arm.shared_metatype.dof_names)==['joint'+str(i+1) for i in range(8)]
        names=list(arm.shared_metatype.link_names)
        obj=sim.create_rigid_body_view(paths)
        order=list(obj.prim_paths)
        assert obj.count==len(paths) and set(order)==set(paths),(order,paths)
        take=np.array([order.index(p) for p in paths])
        com=obj.get_coms()[take,:3].copy()
        masses=obj.get_masses()[take,0].copy()
        idx=np.arange(2,dtype=np.int32)
        pose=np.zeros((2,8),dtype='f')
        pose[:,6:]=.044
        arm.set_dof_positions(pose,idx)
        arm.set_dof_velocities(np.zeros_like(pose),idx)
        arm.set_dof_position_targets(pose,idx)
        for i in range(100):
            manager.simulate(DT,(i+1)*DT)
            manager.fetch_results()
        fingers=[ARMS[info['side']]+'/link'+str(j) for j in (7,8)]
        length=len(actions)*SUB
        # impulses [finger0, finger1, table support, unexpected, self], deepest penetration
        contact=np.zeros((length,6),dtype='f')
        pressure=np.zeros((length,2,len(paths)),dtype='f')
        positions=np.zeros((length,2,3),dtype='f')
        normals=np.zeros_like(positions)
        velocity=obj.get_velocities()[take].copy()
        qvel=arm.get_dof_velocities().copy()
        unexpected=set()
        ids={}
        pairs=set()
        errors=[]
        def actor(i):
            if i not in ids:ids[i]=str(PhysicsSchemaTools.intToSdfPath(i))
            return ids[i]
        def callback(headers,data):
          try:
            for h in headers:
                if not h.num_contact_data:continue
                x,y=actor(h.actor0),actor(h.actor1)
                if x in by_path or y in by_path:
                    if x not in by_path:x,y=y,x
                    if y in by_path:
                        if by_path[x]==by_path[y]:continue
                        col=3
                    elif y=='/World/Table':
                        if by_path[x]!=target:continue
                        col=2
                    elif y in fingers and by_path[x]==target:col=fingers.index(y)
                    else:col=3
                else:
                    if 'base_link' in x+y and '/World/Table' in [x,y]:continue
                    col=3 if '/World/Table' in [x,y] else 4
                for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[j]
                    magnitude=math.sqrt(sum(u*u for u in d.impulse))/DT
                    if magnitude>.01:pairs.add((x,y))
                    contact[it,5]=max(contact[it,5],-float(d.separation))
                    if col==3 and magnitude>.01:unexpected.add((x,y))
                    if col<2:
                        pressure[it,col,paths.index(x)]+=magnitude
                        for k in range(3):
                            positions[it,col,k]+=d.position[k]*magnitude
                            normals[it,col,k]+=d.normal[k]*magnitude
                    contact[it,col]+=magnitude
          except Exception as e:
            if not errors:errors.append(str(e))
        sub=manager.subscribe_contact_report_events(callback)
        qpos=np.empty((length+1,2,8),dtype='f')
        links=np.empty((length+1,2,len(names),7),dtype='f')
        item=np.empty((length+1,len(paths),7),dtype='f')
        qpos[0]=arm.get_dof_positions()
        links[0]=arm.get_link_transforms()
        item[0]=obj.get_transforms()[take]
        for f,action in enumerate(actions):
            if f%60==0:print('t',f,time.perf_counter()-start,flush=True)
            a7=action.reshape(2,7)
            goal=np.hstack((a7[:,:6],np.repeat(a7[:,6:7]*.054-.010,2,axis=1)))
            for i in range(SUB):
                it=f*SUB+i
                arm.set_dof_position_targets(pose+(goal-pose)*((i+1)/SUB),idx)
                manager.simulate(DT,(it+101)*DT)
                manager.fetch_results()
                qpos[it+1]=arm.get_dof_positions()
                links[it+1]=arm.get_link_transforms()
                item[it+1]=obj.get_transforms()[take]
            pose=goal
        if errors:raise RuntimeError(errors[0])
        positions/=np.maximum(contact[:,:2,None],1e-9)
        normals/=np.maximum(contact[:,:2,None],1e-9)
        state=np.zeros((len(actions),2,7),dtype='f')
        state[:,:,:6]=qpos[:-1:SUB,:,:6];state[0,:,6]=1.
        state[1:,:,6]=actions[:-1,6::7]
        state=state.reshape(-1,14)
        print('RUN',info['episode'],round(time.perf_counter()-start,2),'sec','peak',contact.max(0).round(5),'unexpected',sorted(unexpected)[:3],flush=True)
        return dict(device=0,info=json.dumps(info),action=actions,state=state,phase=phase,com=com,masses=masses,
             links=links,link_names=names,item=item,paths=paths,owner=owner,initial_velocity=velocity,initial_qvel=qvel,contact=contact,qpos=qpos,
             contact_by_body=pressure,contact_xyz=positions,contact_normals=normals,pairs=json.dumps(sorted(pairs)),runtime=time.perf_counter()-start)
    finally:
        sub=None
        manager.detach_stage()
        cache.Erase(sid)

