"""CPU check with the real USD assets and all four legs. Run via pickup's usd_python."""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

import dojo_appearance as look
from surfaces import desktop


def build_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    for name in ("Desk", "Edge", "Back", "SideA", "SideB", "Floor",
                 "Leg00", "Leg02", "Leg20", "Leg22"):
        cube = UsdGeom.Cube.Define(stage, "/World/Studio/" + name)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.))
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    sky.CreateIntensityAttr(600.)
    key.CreateIntensityAttr(1200.)
    return SimpleNamespace(s=stage, sky=sky, key=key, timeline=SimpleNamespace(is_playing=lambda: False),
                           scene=desktop(stage)(np.random.default_rng(17), [.4, .4, .4]))


def main():
    for mode in ("legacy", "dojo"):
        studio = build_stage()
        stage = studio.s
        original = stage.GetRootLayer().ExportToString()
        with patch.dict(os.environ, {"X5_APPEARANCE": mode}), patch.object(look, "_quality", return_value={}):
            look.configure(studio, look.profile(mode))
        if mode == "legacy":
            assert original == stage.GetRootLayer().ExportToString()
            continue
        assert (studio.scene["reset_warmup"], studio.scene["reset_samples"]) == (448, 64)
        assert len(studio.scene["wood"]["leg_centers_m"]) == 4
        assert studio.scene["floor"]["ground_top_m"] == -.7175
        assert studio.scene["hidden_parts"] == []
        assert studio.sky.GetTextureFileAttr().Get().resolvedPath
        assert studio.key.GetIntensityAttr().Get() == 0.
        assert studio.sky.GetIntensityAttr().Get() == 1000.
        for name, mdl in ((look.TOP, look.WOOD), (look.SHELL, look.WOOD), (look.GROUND, look.GROUND_MDL)):
            mat = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(name)).ComputeBoundMaterial()[0]
            shader = mat.ComputeSurfaceSource("mdl")[0]
            assert shader.GetSourceAsset("mdl").resolvedPath == str(look.assets() / mdl)
        for name in ("Desk", "Edge", "Floor", "Back", "SideA", "SideB"):
            shape = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Studio/" + name))
            assert shape.ComputeVisibility() == UsdGeom.Tokens.invisible
        print(json.dumps(studio.scene, indent=2))


if __name__ == "__main__":
    main()
