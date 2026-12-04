import argparse
import re
import glob
from pathlib import PurePosixPath
import os
import sys
import numpy as np

from helpers.kit_imports import KitImports

KitImports.test()
from pxr import Usd, UsdGeom, Gf, Sdf, UsdShade


class CullBox:
    def __init__(self, translate, scale):
        self.translate = np.array(translate)
        self.scale = np.array(scale) * 0.5

    def contains(self, points):
        p = np.array(points) - self.translate
        return np.all(np.less(np.abs(p), self.scale), axis=1)


class Culler:
    def __init__(self, cull_object):
        self.cull_object = cull_object
        self.point_map = np.array([])
        self.contained_points = np.array([])

    def setup(self, points, face_count, face_index):
        if self.cull_object is None:
            return points, face_count, face_index

        self.contained_points = self.cull_object.contains(points)

        culled_face_count = []
        culled_face_index = []
        pos = 0
        for count in face_count:
            indices = face_index[pos: pos + count]
            all_in = np.all(self.contained_points[indices])
            if all_in:
                culled_face_count += [count]
                culled_face_index += indices
            pos += count

        mapping = np.full(len(points), -1)
        used_indices = np.squeeze(np.argwhere(self.contained_points))

        mapping[used_indices] = np.arange(0, used_indices.size)[:,]

        points = np.array(points)
        culled_face_count = np.array(culled_face_count)
        culled_face_index = np.array(culled_face_index)
        culled_face_index = mapping[culled_face_index]
        points = points[self.contained_points]
        return points, culled_face_count, culled_face_index

    def cull(self, points):
        if self.cull_object is None:
            return points
        points = np.array(points)
        points = points[self.contained_points]
        return points


def print_progress(text, i, n):
    #    print(f"{text} {i}/{n}", end="\r")
    print(f"{text} {i}/{n}")
    sys.stdout.write("\033[F")  # Cursor up one line
    sys.stdout.write("\033[K")  # Clear to the end of line


def parse_obj_file(obj_file_name):
    points = []
    face_count = []
    face_index = []
    uvs = []
    uv_index = []

    with open(obj_file_name) as obj_file:
        for line in obj_file.readlines():
            if line.startswith('v '):
                point = [float(i) for i in line.strip('\n').split(' ')[1:]]
                points.append(point)
            if line.startswith('vt '):
                uv = [float(i) for i in line.strip('\n').split(' ')[1:]]
                uvs.append(uv)
            if line.startswith('f '):
                fi = []
                ui = []
                for item in line.strip('\n').split(' ')[1:]:
                    t = [int(i) - 1 for i in item.split('/')]
                    fi += [t[0]]
                    if len(t) > 1:
                        ui += [t[1]]
                if len(ui) == len(fi):
                    uv_index += ui
                face_index += fi
                face_count += [len(fi)]

    return points, face_count, face_index, uvs, uv_index


def create_grid_texture(stage):
    material = UsdShade.Material.Define(stage, '/TexModel/boardMat')

    pbrShader = UsdShade.Shader.Define(stage, '/TexModel/boardMat/PBRShader')
    pbrShader.CreateIdAttr("UsdPreviewSurface")
    pbrShader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    pbrShader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    material.CreateSurfaceOutput().ConnectToSource(pbrShader, "surface")

    stReader = UsdShade.Shader.Define(stage, '/TexModel/boardMat/stReader')
    stReader.CreateIdAttr('UsdPrimvarReader_float2')

    diffuseTextureSampler = UsdShade.Shader.Define(stage, '/TexModel/boardMat/diffuseTexture')
    diffuseTextureSampler.CreateIdAttr('UsdUVTexture')
    diffuseTextureSampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set("./grid_square.png")
    diffuseTextureSampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stReader,
                                                                                       'result')
    diffuseTextureSampler.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    pbrShader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        diffuseTextureSampler, 'rgb')

    stInput = material.CreateInput('frame:stPrimvarName', Sdf.ValueTypeNames.Token)
    stInput.Set('st')

    stReader.CreateInput('varname', Sdf.ValueTypeNames.Token).ConnectToSource(stInput)
    return material


def get_frame_number(name):
    lst = re.split('([0-9]+)', name)
    if len(lst) == 1:
        return 1
    else:
        return int(lst[-2])


def create_stage(usd_file_name):
    print(usd_file_name)
    stage: Usd.Stage = Usd.Stage.CreateNew(usd_file_name)

    root_name = "/Root"
    default_prim = UsdGeom.Xform.Define(stage, Sdf.Path(root_name)).GetPrim()
    stage.SetDefaultPrim(default_prim)
    return stage


def convert(stage, obj_file_names, prim_name, cull_box=None):
    root_name = '/Root'

    start_time = min(stage.GetStartTimeCode(), get_frame_number(obj_file_names[0]))
    end_time = max(stage.GetEndTimeCode(), get_frame_number(obj_file_names[-1]))
    stage.SetStartTimeCode(start_time)
    stage.SetEndTimeCode(end_time)

    mesh: UsdGeom.Mesh = UsdGeom.Mesh.Define(stage, f'{root_name}/{prim_name}')
    n = len(obj_file_names)
    culler = Culler(cull_box)
    culled_face_count = []
    culled_face_index = []
    for i, obj_file_name in enumerate(obj_file_names):
        points, face_count, face_index, uvs, uv_index = parse_obj_file(obj_file_name)
        if i == 0:
            culled_points, culled_face_count, culled_face_index = culler.setup(points, face_count, face_index)
        else:
            culled_points = culler.cull(points)

        frame_number = get_frame_number(obj_file_name)
        print_progress(f"Processing {prim_name}", i + 1, n)
        mesh.GetPointsAttr().Set(culled_points, frame_number)

    mesh.GetFaceVertexCountsAttr().Set(culled_face_count)
    mesh.GetFaceVertexIndicesAttr().Set(culled_face_index)

    mesh.GetPrim().GetAttribute('primvars:displayColor').Set([Gf.Vec3f(0.5, 0.4, 0.4)])

    # attr = mesh.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    # attr.Set(uvs)
    #
    # attr = mesh.GetPrim().CreateAttribute("primvars:st:indices", Sdf.ValueTypeNames.IntArray, False)
    # attr.Set(uv_index)

    material = create_grid_texture(stage)
    UsdShade.MaterialBindingAPI(mesh).Bind(material)


def group_files(obj_file_names):
    def natural_sort(l):
        convert_alnum = lambda text: int(text) if text.isdigit() else text.lower()
        alphanum_key = lambda key: [convert_alnum(c) for c in re.split('([0-9]+)', key)]
        return sorted(l, key=alphanum_key)

    ext = '.usd'
    groups = dict()
    for obj_file_name in obj_file_names:
        usd_file_name = obj_file_name.replace('.obj', ext)
        usd_file_name = re.sub('\.\d+\.usd', '.usd', usd_file_name)
        if not obj_file_name.endswith('.obj') or not usd_file_name.endswith(ext):
            print(f'Skipping {obj_file_name}')
            continue

        if usd_file_name not in groups.keys():
            groups[usd_file_name] = []
        groups[usd_file_name].append(obj_file_name)

    for usd_file_name, obj_file_names in groups.items():
        obj_file_names = natural_sort(obj_file_names)
        prim_name = PurePosixPath(usd_file_name).stem
        yield usd_file_name, obj_file_names, prim_name


def main():
    input_names = [n for name in args.file_name for n in glob.glob(name)]
    one_file = True

    cull_box = CullBox([35, 110, 0], [70, 36, 50])

    if one_file:
        one_file_name = '/home/jmancewicz/usda/both.usd'
        stage = create_stage(one_file_name)
        for usd_file_name, obj_file_names, prim_name in group_files(input_names):
            print(obj_file_names, usd_file_name, prim_name)
            convert(stage, obj_file_names, prim_name, cull_box)
        # print(stage.GetRootLayer().ExportToString())
        stage.Save()
        os.system(f'/home/jmancewicz/Downloads/usdview/usdview {one_file_name}')

    else:
        for usd_file_name, obj_file_names, prim_name in group_files(input_names):
            stage = create_stage(usd_file_name)
            print(obj_file_names, usd_file_name, prim_name)
            convert(stage, obj_file_names, prim_name, cull_box)
            stage.Save()
            os.system(f'/home/jmancewicz/Downloads/usdview/usdview {usd_file_name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Mesh.')
    parser.add_argument('file_name', type=str, nargs='+', help='The input Usd file')

    args = parser.parse_args()
    main()
