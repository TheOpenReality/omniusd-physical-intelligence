"""Mounted appliances, dual X5 drives, and 120 Hz PhysX measurements."""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from motion import BASES, HZ

ARMS = ['/World/Left', '/World/Right']
OVEN = '/World/Oven'
# Preserve the authored floor offset of each appliance, including M2's feet.
MOUNT = {'M1': (.030, -.035, 0.), 'M2': (-.195, -.193, .012),
         'M3': (-.2975, -.1775, 0.), 'M4': (0., 0., 0.)}
# Housing link, support link, and the contact surface under that link.
SUPPORT = {'M1': ('Chassis', 'Turntable', 'Collision_Glass'),
           'M2': ('Case', 'Plate', 'Contact/Deck'),
           'M3': ('Cabinet', 'Cabinet', 'Contact/Flatbed'),
           'M4': ('Chassis', 'Turntable', 'PlatterCollision')}
APERTURE_DEG = {'M1': 105., 'M2': 100., 'M3': 90., 'M4': 91.2}


def make_stage(robot_usd):
    from pxr import Usd, UsdPhysics as P, UsdGeom as G, Gf, PhysxSchema as PX
    s = Usd.Stage.CreateInMemory()
    G.SetStageMetersPerUnit(s, 1.)
    P.SetStageKilogramsPerUnit(s, 1.)
    G.SetStageUpAxis(s, 'Z')
    s.SetDefaultPrim(G.Xform.Define(s, '/World').GetPrim())
    scene = P.Scene.Define(s, '/World/Physics')
    scene.CreateGravityDirectionAttr((0., 0., -1.))
    scene.CreateGravityMagnitudeAttr(9.81)
    ph = PX.PhysxSceneAPI.Apply(scene.GetPrim())
    ph.CreateEnableGPUDynamicsAttr(False)
    ph.CreateBroadphaseTypeAttr('MBP')
    ph.CreateSolverTypeAttr('TGS')
    ph.CreateTimeStepsPerSecondAttr(HZ)
    ph.CreateEnableEnhancedDeterminismAttr(True)

    table = G.Cube.Define(s, '/World/Table')
    table.CreateSizeAttr(1.)
    table.AddTranslateOp().Set(Gf.Vec3d(0., -.25, -.025))
    table.AddScaleOp().Set(Gf.Vec3f(1.6, 1.18, .05))
    table.CreateDisplayColorAttr([(.41, .31, .24)])
    P.CollisionAPI.Apply(table.GetPrim())
    PX.PhysxCollisionAPI.Apply(table.GetPrim()).CreateContactOffsetAttr(.0005)

    for path, xyz in zip(ARMS, BASES):
        arm = s.DefinePrim(path)
        arm.GetReferences().AddReference(str(robot_usd))
        tr = G.Xformable(arm)
        tr.ClearXformOpOrder()
        tr.AddTranslateOp(opSuffix='base').Set(Gf.Vec3d(*xyz))
        tr.AddRotateZOp(opSuffix='base').Set(90.)
        base = s.GetPrimAtPath(path+'/base_link')
        joint = P.FixedJoint.Define(s, base.GetPath().AppendChild('mount'))
        joint.CreateBody1Rel().SetTargets([base.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, xyz)))
        joint.CreateLocalRot0Attr(Gf.Quatf(.70710678, 0., 0., .70710678))
        art = PX.PhysxArticulationAPI.Apply(base)
        art.CreateSolverPositionIterationCountAttr(24)
        art.CreateSolverVelocityIterationCountAttr(8)
        art.CreateSleepThresholdAttr(0.)
        art.CreateEnabledSelfCollisionsAttr(True)
        for i in range(1, 9):
            j = s.GetPrimAtPath(f'{path}/joints/joint{i}')
            drive = P.DriveAPI.Get(j, 'angular' if i <= 6 else 'linear')
            drive.CreateStiffnessAttr(np.deg2rad(4400.) if i <= 6 else 2300.)
            drive.CreateDampingAttr(np.deg2rad(40.) if i <= 6 else 100.)
            drive.CreateMaxForceAttr(100.)
            if i <= 6:
                api = PX.PhysxJointAPI.Apply(j)
                api.CreateArmatureAttr(.01)
                api.CreateMaxJointVelocityAttr(np.rad2deg(5.))
    for p in s.Traverse():
        if p.HasAPI(P.RigidBodyAPI):
            PX.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            api = PX.PhysxRigidBodyAPI.Apply(p)
            api.CreateSleepThresholdAttr(0.)
            if str(p.GetPath()).startswith(tuple(ARMS)):
                api.CreateDisableGravityAttr(True)
    return s


def build(role, oven_usd, food_usd, robot_usd, xy):
    from pxr import Usd, UsdPhysics as P, UsdGeom as G, Gf, PhysxSchema as PX
    s = make_stage(robot_usd)
    oven = s.DefinePrim(OVEN)
    oven.GetReferences().AddReference(str(oven_usd))
    for engine in ('Newton','MuJoCo','PhysX'):
        if engine in oven.GetVariantSets().GetNames():
            oven.GetVariantSet(engine).SetVariantSelection('Enabled' if engine=='PhysX' else 'Disabled')
    for p in list(Usd.PrimRange(oven)):
        if p.IsA(P.Scene):
            p.SetActive(False)
    G.Xformable(oven).AddTranslateOp(opSuffix='mount').Set(Gf.Vec3d(*MOUNT[role]))
    case, plate, collider = SUPPORT[role]
    chassis = s.GetPrimAtPath(OVEN+'/'+case)
    if oven.HasAPI(P.ArticulationRootAPI):
        oven.RemoveAPI(P.ArticulationRootAPI)
        oven.RemoveAPI(PX.PhysxArticulationAPI)
    P.ArticulationRootAPI.Apply(chassis)
    a = PX.PhysxArticulationAPI.Apply(chassis)
    a.CreateSolverPositionIterationCountAttr(24)
    a.CreateSolverVelocityIterationCountAttr(8)
    a.CreateSleepThresholdAttr(0.)
    a.CreateEnabledSelfCollisionsAttr(role != 'M4')
    mount = P.FixedJoint.Define(s, str(chassis.GetPath())+'/mount')
    mount.CreateBody1Rel().SetTargets([chassis.GetPath()])
    world = G.Xformable(chassis).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    mount.CreateLocalPos0Attr(Gf.Vec3f(world.ExtractTranslation()))
    mount.CreateLocalRot0Attr(Gf.Quatf(world.ExtractRotationQuat()))
    platform = OVEN+'/'+plate
    surface = platform+'/'+collider
    bbox = G.BBoxCache(Usd.TimeCode.Default(), ['default','proxy','render','guide'])
    bounds = bbox.ComputeWorldBound(s.GetPrimAtPath(surface)).ComputeAlignedRange()
    top = np.array(bounds.GetMidpoint())
    top[2] = bounds.GetMax()[2]
    platform_tf = G.Xformable(s.GetPrimAtPath(platform)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    local = np.array(platform_tf.GetInverse().Transform(Gf.Vec3d(*top)))
    holder = G.Xform.Define(s, '/World/Release')
    food = s.DefinePrim('/World/Release/Food')
    food.GetReferences().AddReference(str(food_usd))
    food.GetVariantSet('PhysX').SetVariantSelection('Enabled')
    body, = [p for p in Usd.PrimRange(food) if p.HasAPI(P.RigidBodyAPI)]
    com = np.array(P.MassAPI(body).GetCenterOfMassAttr().Get(),float)
    shape = bbox.ComputeWorldBound(body).ComputeAlignedRange()
    delta = np.array([*xy,.002]) - np.array([*shape.GetMidpoint()[:2],shape.GetMin()[2]])
    holder.AddTranslateOp().Set(Gf.Vec3d(*delta))
    for p in [body, *Usd.PrimRange(oven)]:
        if p.HasAPI(P.RigidBodyAPI):
            PX.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            PX.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.)
    rb = PX.PhysxRigidBodyAPI.Apply(body)
    rb.CreateLinearDampingAttr(2.)
    rb.CreateAngularDampingAttr(2.)
    rb.CreateMaxDepenetrationVelocityAttr(1.)
    print('SUPPORT', surface, top, 'COM', com)
    return s, (str(body.GetPath()), str(chassis.GetPath()), platform, surface, local, com)


def at(p, offset):
    return p[:3] + Rotation.from_quat(p[3:]).apply(offset)


def sensors(role, joints, timer):
    """Measure door, timer and start from joint travel in radians and metres."""
    angle = APERTURE_DEG[role]
    if role == 'M1':
        aperture = -math.degrees(joints['DoorHinge']) / angle
        timer = joints['DialTurn'] >= math.radians(20.)
    elif role == 'M2':
        # The push button releases the door latch. Minutes alone starts M2.
        aperture = -math.degrees(joints['Hinge']) / angle
        return aperture, joints['Minutes'] >= math.radians(20.), False
    elif role == 'M3':
        aperture = np.rad2deg(joints['Hinge']) / angle
        timer = abs(joints['Turn']) >= np.deg2rad(20)
    else:
        aperture = np.rad2deg(joints['DoorHinge']) / angle
        timer = (timer or joints['TimePlusPress'] >= .0015) and joints['CancelPress'] < .0015
    return aperture, bool(timer), joints['StartPress'] >= .0015


def simulate(stage, spec, role, out, initial, control):
    from pxr import UsdUtils, PhysicsSchemaTools
    import omni.physx
    import omni.physics.tensors as tensors
    import carb
    from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
    carb.settings.get_settings().set(SETTING_UPDATE_TO_USD, False)
    food, chassis, platform, surface, local, com = spec
    # M2 and M4 have free trays outside the articulation. M3 has a flatbed.
    tray_link = SUPPORT[role][1] if role in ('M2', 'M4') else None
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    mgr = omni.physx.get_physx_simulation_interface()
    paths, forces = {}, {}
    support = False
    def path(num):
        if num not in paths:
            paths[num] = str(PhysicsSchemaTools.intToSdfPath(num))
        return paths[num]
    def contacts(headers, data):
        nonlocal support
        for h in headers:
            pair = tuple(sorted((path(h.actor0),path(h.actor1))))
            for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                d = data[j]
                force = float(np.linalg.norm(d.impulse))*HZ
                if force <= .001:
                    continue
                forces[pair] = forces.get(pair,0.)+force
                if food in pair and platform in pair and abs(d.impulse[2])*HZ > .001:
                    if platform!=chassis or surface in (path(h.collider0),path(h.collider1)):
                        support = True
    ticks = 0
    def tick():
        nonlocal support, ticks
        support = False
        forces.clear()
        mgr.simulate(1/HZ, ticks/HZ)
        mgr.fetch_results()
        ticks += 1
    sub = None
    states, poses, foods, qs, targets, rows = [], [], [], [], [], []
    try:
        mgr.attach_stage(key.ToLongInt())
        tick()
        sim = tensors.create_simulation_view('numpy',key.ToLongInt())
        arms = sim.create_articulation_view('/World/*/base_link')
        oven = sim.create_articulation_view(chassis)
        obj = sim.create_rigid_body_view(food)
        tray = sim.create_rigid_body_view(platform) if tray_link else None
        print('SCENE',arms.prim_paths,oven.count,obj.count,oven.shared_metatype.fixed_base if oven.count else None,list(arms.shared_metatype.dof_names))
        if (list(arms.prim_paths)!=[p+'/base_link' for p in ARMS] or oven.count!=1 or obj.count!=1
                or list(arms.shared_metatype.dof_names)!=[f'joint{i}' for i in range(1,9)]):
            raise RuntimeError('Expected two X5s, a mounted appliance and one free food')
        root0 = oven.get_root_transforms()[0].copy()
        names = list(oven.shared_metatype.dof_names)
        links = list(arms.shared_metatype.link_names)
        parts = list(oven.shared_metatype.link_names) + ([tray_link] if tray is not None else [])
        plate = parts.index(SUPPORT[role][1])
        print('DOFS', names, 'PARTS', parts)
        idx = np.arange(2,dtype=np.int32)
        q = np.asarray(initial, dtype='f')
        arms.set_dof_positions(q,idx)
        arms.set_dof_velocities(np.zeros_like(q),idx)
        arms.set_dof_position_targets(q,idx)
        sub = mgr.subscribe_contact_report_events(contacts)
        for _ in range(HZ):
            tick()
        timer = False
        def step(phase, command):
            nonlocal timer
            q = np.ascontiguousarray(command,dtype='f')
            arms.set_dof_position_targets(q,idx)
            tick()
            joints = dict(zip(names,map(float,oven.get_dof_positions()[0])))
            dish = oven.get_link_transforms()[0].copy()
            if tray is not None:
                dish = np.vstack([dish, tray.get_transforms()[0]])
            p = obj.get_transforms()[0].copy()
            speed = float(np.linalg.norm(obj.get_velocities()[0,:3]))
            states.append(arms.get_link_transforms().copy())
            poses.append(dish)
            foods.append(p)
            qs.append(arms.get_dof_positions().copy())
            targets.append(q.copy())
            pairs = {frozenset(pair) for pair in forces}
            pinch = any(all({f'{side}/link{i}',food} in pairs for i in (7,8)) for side in ARMS)
            aperture, timer, start = sensors(role, joints, timer)
            row = dict(t=len(rows)/HZ, stage=phase, food_xyz_m=at(p,com).tolist(),
                       center_xyz_m=at(dish[plate],local).tolist(), speed_m_s=speed,
                       door_fraction=float(np.clip(aperture,0.,1.)), grasped=pinch,
                       on_plate=bool(support), timer_set=bool(timer), start_pressed=start,
                       housing_contact=any(chassis in pair and any(b.startswith(tuple(ARMS)) for b in pair) for pair in pairs),
                       oven=joints, arms=qs[-1].tolist(), contact_N={'|'.join(k):v for k,v in forces.items()})
            rows.append(row)
            log.write(json.dumps(row,allow_nan=False)+'\n')
        def snapshot():
            log.flush()
            return states[-1], poses[-1], foods[-1], qs[-1]
        with (out/'trace.jsonl').open('x') as log:
            step('settle',q)
            result = control(step,snapshot,links,parts,rows)
        root1 = oven.get_root_transforms()[0].copy()
        trajectory = np.asarray(poses)[:,parts.index(SUPPORT[role][0])]
        drift = float(np.linalg.norm(trajectory[:,:3]-root0[:3],axis=1).max())
        print('MOUNT peak drift in m',drift)
        result.update(fixture='world_fixed_joint',max_drift_m=drift)
        if drift > .001:
            raise RuntimeError('Oven mount drift exceeded 1 mm')
        result.update(fixed_base=bool(oven.shared_metatype.fixed_base),root_first=root0.tolist(),root_final=root1.tolist())
        return rows,result
    finally:
        sub = None
        mgr.detach_stage()
        cache.Erase(key)
        if states:
            np.savez_compressed(out/'measured.npz',arms=states, arm_links=links, oven=poses, oven_links=parts,
                                food=foods,joints=qs,q_target=targets)
