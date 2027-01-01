"""Synchronized RGB and measured X5 readings from a separate, stopped RTX stage."""
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ('high', 'left_wrist', 'right_wrist')
RES = (640, 480)


def matrix(pose):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    m[:3, 3] = pose[:3]
    return m


def camera_pose(xyz, angles):
    return matrix([*xyz, *Rotation.from_euler('xyz', angles, degrees=True).as_quat()])


HEAD = camera_pose([0, -1.06, .76], [55, 0, 0])
WRIST = camera_pose([0, 0, .001], [0, -80, 0]) @ camera_pose([0]*3, [0, 0, -90])


class Cameras:
    """Only RGB, calibrated projections and measured robot state enter observations."""
    def __init__(self, app, scene, arm_links, oven_links):
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        import carb
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
        from env.camera_manager.capture.render_sync import zero_delay_active
        if not zero_delay_active():
            raise RuntimeError('Synchronous rendering is required')

        self.app = app
        self.cold = True
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.stop()
        settings = carb.settings.get_settings()
        settings.set('/app/viewport/grid/enabled', False)
        display = '/persistent/app/viewport/displayOptions'
        settings.set(display, (settings.get(display) or 0) & ~(1 << 6))
        for name, value in {'aa/op':0, 'motionblur/enabled':False, 'dof/enabled':False,
                            'tonemap/autoExposure/enabled':False}.items():
            settings.set('/rtx/post/'+name, value)
        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        stage.DefinePrim('/World').GetReferences().AddReference(str(Path(scene).resolve()))
        # The packaged shader imports UsdPreviewSurfaceLib, absent beside the
        # original MDL. Resolve Kit's bundled family in this render layer only.
        mdl = Path(os.environ['CARB_APP_PATH']) / 'mdl/rtx/UsdPreviewSurface.mdl'
        for node in stage.Traverse():
            source = node.GetAttribute('info:mdl:sourceAsset')
            if source and Path(source.Get().path).name == 'UsdPreviewSurface.mdl':
                source.Set(Sdf.AssetPath(str(mdl.resolve(strict=True))))
        UsdLux.DomeLight.Define(stage, '/World/Sky').CreateIntensityAttr(620.)
        key = UsdLux.DistantLight.Define(stage, '/World/Key')
        key.CreateIntensityAttr(1350.)
        key.CreateAngleAttr(12.)
        key.AddRotateXYZOp().Set(Gf.Vec3f(38., -20., 0.))

        # A fixed warm cavity light, identical across all frames.
        lamp = UsdLux.SphereLight.Define(stage, '/World/CavityLight')
        lamp.CreateRadiusAttr(.012)
        lamp.CreateIntensityAttr(9500.)
        lamp.CreateColorAttr(Gf.Vec3f(1., .92, .80))
        lamp.AddTranslateOp().Set(Gf.Vec3d(.065,-.06,.23))

        def op(path):
            node = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            node.ClearXformOpOrder()
            field = node.AddTransformOp(opSuffix='measured')
            node.SetResetXformStack(True)
            return field
        self.arm_ops = [[op('/World/'+side+'/'+n) for n in arm_links] for side in ('Left','Right')]
        self.part_ops = [op('/World/Oven/'+n) for n in oven_links]
        # Attach to the native NVIDIA rigid body. World poses bypass the release
        # mount, which otherwise applies the initial translation a second time.
        root = stage.GetPrimAtPath('/World/Release/Food')
        [body] = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.food_op = op(body.GetPath())
        self.sensor = list(arm_links).index('camera')
        # Oblique head camera keeps the M3 table in view behind the right arm.
        self.head = camera_pose([-.24,-1.06,.76],[55,0,-15]) if 'Cabinet' in oven_links else HEAD
        self.cams, self.rps, self.anns, self.intrinsics = [], [], [], {}
        for i, name in enumerate(CAMERAS):
            path = '/World/Camera_'+name
            cam = UsdGeom.Camera.Define(stage, path)
            f, aperture = (18., 22.212) if i == 0 else (13., 20.955)
            cam.CreateFocalLengthAttr(f)
            cam.CreateHorizontalApertureAttr(aperture)
            cam.CreateVerticalApertureAttr(aperture*.75)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.005, 10.))
            self.intrinsics[name] = dict(fx=640*f/aperture, fy=640*f/aperture, cx=320., cy=240.)
            self.cams.append(op(path))
            product = rep.create.render_product(path, RES, name='RUA_'+name)
            rgb = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
            rgb.attach([product])
            self.rps.append(product)
            self.anns.append(rgb)

    def observe(self, arms, oven, food, measured):
        from pxr import Gf, Sdf
        def set_op(op, pose):
            op.Set(Gf.Matrix4d(pose.T.tolist()))
        poses = [self.head] + [matrix(side[self.sensor]) @ WRIST for side in arms]
        with Sdf.ChangeBlock():
            for fields, links in zip(self.arm_ops, arms, strict=True):
                for field, pose in zip(fields, links, strict=True):
                    set_op(field, matrix(pose))
            for field, pose in zip(self.part_ops, oven, strict=True):
                set_op(field, matrix(pose))
            set_op(self.food_op, matrix(food))
            for field, pose in zip(self.cams, poses, strict=True):
                set_op(field, pose)
        from env.camera_manager.capture.render_sync import dispatcher_time
        if self.cold:
            for _ in range(30):
                self.app.update()
            self.cold = False
        stamp = dispatcher_time()
        for _ in range(6):
            self.app.update()
            if dispatcher_time() is not None and dispatcher_time() != stamp:
                break
        else:
            raise RuntimeError('No fresh camera observation')
        if self.timeline.is_playing():
            raise RuntimeError('Renderer must not advance physics')
        rgb = {name: ann.get_data()[:, :, :3].copy() for name,ann in zip(CAMERAS,self.anns)}
        for name, frame in rgb.items():
            # A close-up of a smooth occluder may fill either wrist camera.
            if frame.shape != (480,640,3) or frame.dtype != np.uint8 or (name=='high' and frame.std() < 2):
                raise ValueError(f'Invalid RGB from {name}')
        obs = dict(arms=np.asarray(measured).tolist(), resolution=RES, intrinsics=self.intrinsics,
                   world_from_usd_camera={n:m.tolist() for n,m in zip(CAMERAS, poses)})
        return rgb, obs

    def close(self):
        for ann,rp in zip(self.anns,self.rps):
            ann.detach([rp.path])
            rp.destroy()
