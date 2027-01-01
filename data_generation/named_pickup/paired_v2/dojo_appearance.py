"""Opt-in RoboDojo appearance for stopped X5 playback, independent of physics."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

ROOM = "Room/Simple_Room_nolight/simple_room_nolight.usd"
STAND = "Object/RoboDojo/Geometry/camera_stand/00000/object.usd"
HDR = "Background/brown_photostudio_02_4k.hdr"
WOOD = "Material/material_0122/Mahogany_Planks.mdl"
PRESET = "third_party/IsaacLab/apps/rendering_modes/quality.kit"
NAME = "dojo-look-3"
# Fitted on fixed background regions of RoboDojo training frames only.
ROOM_EV = 0.
ROOT = "/World/Studio/DojoStand"
PARTS = ROOT + "/Source/base_br/"
PLATE = PARTS + "Camera_stand/base/Mesh_1"
# env_cfg/scene/default.yml and env/scene_manager/layout_manager.py,
# select_ground, select_table, cluttered_generator_init. The local origin
# in the X5 playback stage is at the height of the table surface.
GROUND_FRAME_M = 0.10 / 2
TABLE_TOP_M = 0.74 + 0.05 / 2
POSITION_M = (0.0, -0.47, 0.715 + GROUND_FRAME_M - TABLE_TOP_M)
TOP = "/World/Studio/Top"
SHELL = "/World/Studio/DojoTableShell"
MDL_MATERIAL = "/World/DeskMahogany"
# Official RoboDojo env_cfg/scene/default.yml, in the pickup z=0 convention.
CORNERS = [(-.70, -.60, 0.), (.70, -.60, 0.), (.70, .50, 0.), (-.70, .50, 0.)]
UV = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
GROUND_MDL = "Material/material_0564/Wood_Tiles_Fineline.mdl"
GROUND = "/World/Studio/DojoGround"
ROOM_FLOOR = ("/World/Studio/DojoRoom/Source/simple_room/"
              "Towel_Room01_floor_bottom_218/Towel_Room01_floor_bottom")


def assets():
    return Path(os.environ["ROBODOJO_ROOT"]) / "Assets"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=2)
def profile(mode):
    """Freeze the extra local visual inputs into the paired plan before physics."""
    if mode == "legacy":
        return None
    if mode != "dojo":
        raise ValueError("Expected X5_APPEARANCE=legacy or dojo")
    root = assets()
    paths = {root / name for name in (ROOM, STAND, HDR, WOOD, GROUND_MDL)}
    for name in (ROOM, STAND, WOOD, GROUND_MDL):
        paths.update(p for p in (root / name).parent.rglob("*") if p.is_file())
    return dict(name=NAME, code=digest(Path(__file__)), preset=digest(root.parent / PRESET),
                files={str(p.relative_to(root)): digest(p) for p in sorted(paths)})


def _reference(stage, name, file, xyz, scale, rx):
    from pxr import Gf, UsdGeom
    path = "/World/Studio/" + name
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    xf.AddRotateXOp().Set(float(rx))
    xf.AddScaleOp().Set(Gf.Vec3f(scale))
    dst = stage.DefinePrim(path + "/Source")
    if not dst.GetReferences().AddReference(str(assets() / file)) or not dst.GetChildren():
        raise ValueError(f"Cannot load {file}")


def _stand(stage):
    import numpy as np
    from pxr import Usd, UsdGeom
    _reference(stage, "DojoStand", STAND, POSITION_M, 1., -90.)
    plate = UsdGeom.Mesh.Get(stage, PLATE)
    if not plate or plate.ComputeVisibility() == UsdGeom.Tokens.invisible:
        raise ValueError("Missing camera stand plate")
    # Verify the composed mesh in world coordinates, including its USD reference.
    matrix = np.asarray(plate.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    xyz = np.asarray(plate.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
    bounds = np.stack([xyz.min(axis=0), xyz.max(axis=0)])
    if not np.allclose(bounds, [[-.15, -.515, 0.], [.15, -.425, .01]], rtol=0, atol=5e-5):
        raise ValueError(f"Unexpected camera stand plate bounds {bounds}")
    return dict(stand_position_m=list(POSITION_M), stand_rotate_x_deg=-90.0,
                stand_plate_bounds_m=bounds.tolist(), hidden_parts=[])


def _bind(mesh, material):
    from pxr import UsdShade
    api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    if (not api.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            or api.ComputeBoundMaterial()[0].GetPath() != material.GetPath()):
        raise RuntimeError(f"Material binding failed on {mesh.GetPath()}")


def _bind_mdl(stage, mesh, path, mdl):
    """Author the Kit MDL render context directly without requiring Kit commands."""
    from pxr import Sdf, UsdShade
    mdl = Path(mdl).resolve(strict=True)
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, str(path) + "/Shader")
    if (not shader.SetSourceAsset(Sdf.AssetPath(str(mdl)), "mdl")
            or not shader.SetSourceAssetSubIdentifier(mdl.stem, "mdl")):
        raise RuntimeError(f"Cannot author MDL {mdl}")
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    out.SetRenderType("material")
    for create in (material.CreateSurfaceOutput, material.CreateVolumeOutput,
                   material.CreateDisplacementOutput):
        if not create("mdl").ConnectToSource(out):
            raise RuntimeError(f"Cannot connect material {path}")
    source, output_name, _ = material.ComputeSurfaceSource("mdl")
    if (not source or output_name != "out" or source.GetPath() != shader.GetPath()
            or source.GetSourceAssetSubIdentifier("mdl") != mdl.stem
            or source.GetSourceAsset("mdl").resolvedPath != str(mdl)):
        raise RuntimeError(f"Unresolved MDL {mdl}")
    _bind(mesh, material)
    return material


def _table(stage, top):
    from pxr import Gf, Sdf, UsdGeom
    # The original support and trim are separate display cubes. Replace them with
    # four sides and a bottom. Only the existing Top has a face at z=0.
    hidden = []
    for name in ("Desk", "Edge"):
        prim = stage.GetPrimAtPath("/World/Studio/" + name)
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(name)
    if (list(top.GetFaceVertexIndicesAttr().Get()) != [0, 1, 2, 3]
            or top.GetOrderedXformOps()):
        raise ValueError("Expected an untransformed pickup tabletop quad")
    top.GetPointsAttr().Set(CORNERS)
    top.GetExtentAttr().Set([CORNERS[0], CORNERS[2]])
    st = UsdGeom.PrimvarsAPI(top).GetPrimvar("st")
    if not st or st.IsIndexed() or not st.Set(UV):
        raise RuntimeError("Cannot assign tabletop UVs")
    shell = UsdGeom.Mesh.Define(stage, SHELL)
    bottom = [(x, y, -.05) for x, y, _ in CORNERS]
    shell.CreatePointsAttr().Set(CORNERS + bottom)
    shell.CreateFaceVertexCountsAttr().Set([4] * 5)
    shell.CreateFaceVertexIndicesAttr().Set([
        4, 5, 1, 0,  5, 6, 2, 1,  6, 7, 3, 2,  7, 4, 0, 3,  7, 6, 5, 4])
    shell.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    shell.CreateExtentAttr().Set([bottom[0], CORNERS[2]])
    UsdGeom.PrimvarsAPI(shell).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(UV * 5)
    # Keep the collector's visual supports under the shifted slab. The original
    # legs are 0.725 m high and penetrate the underside by 12.5 mm.
    legs = {}
    for i in (-1, 1):
        for j in (-1, 1):
            name = f"Leg{i+1}{j+1}"
            leg = stage.GetPrimAtPath("/World/Studio/" + name)
            if leg:
                xyz = [.65 * i, .48 * j - .05, -.40]
                if not leg.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*xyz)):
                    raise RuntimeError(f"Cannot place {name}")
                legs[name] = xyz
    return shell, hidden, legs


def _desktop(stage):
    from pxr import UsdGeom
    top = UsdGeom.Mesh.Get(stage, TOP)
    shell, hidden, legs = _table(stage, top)
    _bind(shell, _bind_mdl(stage, top, MDL_MATERIAL, assets() / WOOD))
    return dict(bounds_m=[[-.7, -.6, -.05], [.7, .5, 0.]], uv=UV, hidden=hidden, leg_centers_m=legs)


def _ground(stage):
    from pxr import Gf, Sdf, Usd, UsdGeom
    floor = stage.GetPrimAtPath(ROOM_FLOOR)
    if not floor or stage.GetPrimAtPath(GROUND):
        raise ValueError("Expected the room without an additional ground")
    # env/scene_manager/objects/ground.py uses a 2-unit cube, half extents
    # (3.5, 3.5, .05), then a local translation. The order matters. The
    # reference frame change from RoboDojo to playback is applied first.
    mesh = UsdGeom.Mesh.Define(stage, GROUND)
    mesh.AddTranslateOp(opSuffix="tableFrame").Set(Gf.Vec3d(0., 0., -TABLE_TOP_M))
    mesh.AddScaleOp().Set(Gf.Vec3f(3.5, 3.5, .05))
    mesh.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.05))
    mesh.CreatePointsAttr([(x, y, z) for z in (-1, 1)
                           for y in (-1, 1) for x in (-1, 1)])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([
        4, 5, 7, 6, 1, 0, 2, 3, 2, 6, 7, 3,
        0, 1, 5, 4, 5, 1, 3, 7, 0, 4, 6, 2,
    ])
    mesh.CreateNormalsAttr([(0, 0, 1), (0, 0, -1), (0, 1, 0),
                            (0, -1, 0), (1, 0, 0), (-1, 0, 0)])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)

    _bind_mdl(stage, mesh, GROUND + "/Looks/Fineline", assets() / GROUND_MDL)

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    top = bounds.ComputeWorldBound(mesh.GetPrim()).ComputeAlignedBox().GetMax()[2]
    parquet = bounds.ComputeWorldBound(floor).ComputeAlignedBox().GetMax()[2]
    if abs(top + .7175) > 1.e-5 or top - parquet < .02:
        raise ValueError(f"Unexpected floor levels in table frame: {top}, {parquet}")
    return dict(ground_mdl=GROUND_MDL, ground_size_m=[7., 7., .1],
                ground_top_m=round(top, 7), room_floor_top_m=round(parquet, 7),
                floor_separation_mm=round((top - parquet) * 1000, 3))


def _quality():
    import carb
    import omni.replicator.core as rep
    import tomllib

    def flatten(tree, prefix=""):
        for name, value in tree.items():
            key = prefix + "/" + name
            if isinstance(value, dict):
                yield from flatten(value, key)
            else:
                yield key, value

    settings = carb.settings.get_settings()
    preset = dict(flatten(tomllib.loads((assets().parent / PRESET).read_text())))
    for key, value in preset.items():
        settings.set(key, value)
    rep.settings.set_render_rtx_realtime(antialiasing="DLAA")
    return {k: settings.get(k) for k in [*preset, "/rtx/post/aa/op"]}


def configure(studio, expected):
    if expected != profile(os.environ.get("X5_APPEARANCE", "legacy")):
        raise ValueError("The recorded appearance profile changed")
    if expected is None:
        return
    if studio.timeline.is_playing():
        raise RuntimeError("Cannot apply a visual profile during physics")
    from pxr import Sdf, UsdGeom
    stage = studio.s
    for name in ("Back", "SideA", "SideB", "Floor"):
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Studio/" + name)).MakeInvisible()
    _reference(stage, "DojoRoom", ROOM, (0., 0., -TABLE_TOP_M), .5, 0.)
    light = stage.GetPrimAtPath("/World/Studio/DojoRoom/Source/simple_room/RectLight")
    if not light or not light.GetAttribute("inputs:exposure").Set(ROOM_EV):
        raise ValueError("Missing room light")
    studio.sky.CreateTextureFileAttr().Set(Sdf.AssetPath(str(assets() / HDR)))
    studio.sky.GetIntensityAttr().Set(1000.)
    studio.key.GetIntensityAttr().Set(0.)
    studio.scene.update(visual_profile=NAME, room=ROOM, room_ev=ROOM_EV, stand=STAND,
                        hdr=HDR, sky=1000., key=0., material=WOOD, offset=[0., 0.],
                        uv_scale=1., power=.25, reset_warmup=448, reset_samples=64, **_stand(stage))
    studio.scene.update(wood=_desktop(stage), floor=_ground(stage), quality=_quality())
