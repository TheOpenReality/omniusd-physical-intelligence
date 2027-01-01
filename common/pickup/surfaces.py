"""Studio details for the observation stage. The physics support is a separate, flat collider."""
from pathlib import Path
import os
from pxr import UsdShade,UsdGeom,Sdf,Gf
from functools import lru_cache
MATS=Path(os.environ['ROBODOJO_ROOT'])/'Assets/Material'
NAMES=['0118/Cherry_BaseColor.png','0135/Walnut_Planks_BaseColor.png','0280/ov_wood_grain_b_01_basecolor.png','0325/fine_woven_cotton_diff.jpg','0564/fineline_diff.jpg']
def desktop(s):
    m=UsdGeom.Mesh.Define(s,'/World/Studio/Top')
    m.CreatePointsAttr([(-.72,-.55,0.),(.72,-.55,0.),(.72,.55,0.),(-.72,.55,0.)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0,1,2,3])
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateExtentAttr([(-.72,-.55,0.),(.72,.55,0.)])
    ty=Sdf.ValueTypeNames
    st=UsdGeom.PrimvarsAPI(m).CreatePrimvar('st',ty.TexCoord2fArray,'vertex')
    mat=UsdShade.Material.Define(s,'/World/DeskSurface')
    def shader(tag,kind):
        sh=UsdShade.Shader.Define(s,'/World/DeskSurface/'+tag)
        sh.CreateIdAttr(kind)
        return sh
    readuv=shader('UV','UsdPrimvarReader_float2')
    readuv.CreateInput('varname',ty.Token).Set('st')
    tex=shader('Image','UsdUVTexture')
    tex.CreateInput('sourceColorSpace',ty.Token).Set('sRGB')
    tex.CreateInput('st',ty.Float2).ConnectToSource(readuv.CreateOutput('result',ty.Float2))
    tex.CreateInput('wrapS',ty.Token).Set('repeat')
    tex.CreateInput('wrapT',ty.Token).Set('repeat')
    source=tex.CreateInput('file',ty.Asset)
    bias=tex.CreateInput('bias',ty.Float4)
    gain=tex.CreateInput('scale',ty.Float4)
    pbr=shader('PBR','UsdPreviewSurface')
    pbr.CreateInput('diffuseColor',ty.Color3f).ConnectToSource(tex.CreateOutput('rgb',ty.Float3))
    pbr.CreateInput('roughness',ty.Float).Set(.82)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput('surface',ty.Token))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    def assign(rng,color):
        m=int(rng.integers(8))
        if m>=len(NAMES):m=3
        power=[.6,.65,.70,.17,.6][m]
        nm=NAMES[m]
        path=MATS/('material_'+nm)
        assert path.exists(),path
        source.Set(Sdf.AssetPath(str(path)))
        x,y=rng.uniform(0,.4,2)
        a=rng.uniform(.75,1.5)
        st.Set([(x,y),(x+a,y),(x+a,y+.764*a),(x,y+.764*a)])
        gain.Set(Gf.Vec4f(power,power,power,1.))
        bias.Set(Gf.Vec4f(*[x*(1.-power) for x in color],0.))
        return dict(material=nm,offset=[x,y],uv_scale=a,power=power)
    return assign
