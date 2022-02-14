#!/usr/bin/python3

import random

import numpy as np

SIZE = 50

N_CURVES = 1000
N_SEQ_MIN = 2
N_SEQ_MAX = 5

DX = 0.5
DZ = 0.5
DY = 1.5

WIDTH = 0.1

HEADER = '''#usda 1.0
(
    customLayerData = {
        dictionary cameraSettings = {
            dictionary Front = {
                double3 position = (0, 0, 50050.54361343384)
                double radius = 500
            }
            dictionary Perspective = {
                double3 position = (-28.35518924732765, 14.801310500670358, 17.74391209588319)
                double3 target = (5.894879715031541, 3.870833523749154, 0.11205347957777824)
            }
            dictionary Right = {
                double3 position = (-50048.26319503784, 0, -1.1112946828326163e-11)
                double radius = 500
            }
            dictionary Top = {
                double3 position = (-4.331113853512327e-12, 50015.40000009537, 1.1105649733188587e-11)
                double radius = 500
            }
            string boundCamera = "/OmniverseKit_Persp"
        }
        dictionary renderSettings = {
            bool "rtx:ReLAX:enable" = 0
            bool "rtx:pathtracing:stochasticLCRefresh" = 0
        }
    }
    defaultPrim = "World"
    metersPerUnit = 0.009999999776482582
    upAxis = "Y"
)
'''


def n_points_for_segments(n_segments):
    n_points = (n_segments + 1) * 3 - 2
    return n_points


def n_cvs_for_segments(n_segments):
    n_cvs = n_segments + 1
    return n_cvs


def make_curves():
    print(HEADER)
    print('def Xform "World"')
    print('{')
    print('    def BasisCurves "curves"')
    print('    {')
    print_curves_attrs()
    print('    }')
    print('}')


def get_random(size):
    value = random.random() * 2 * size - size
    return value


def get_cvs(n_cvs):
    p = np.array([get_random(SIZE), 0, get_random(SIZE)])
    cvs = [p]

    for j in range(n_cvs - 1):
        o = np.array([get_random(DX), DY, get_random(DZ)])
        cvs.append(cvs[-1] + o)
    return cvs


def get_points(cvs):
    points = []
    n_cvs = len(cvs)
    for i in range(n_cvs):
        w = 0.666
        # w = 0.5
        if i > 0:
            handle = cvs[i] + 0.0
            handle[1] = cvs[i][1] * w + cvs[i - 1][1] * (1 - w)
            points.append(handle)
        points.append(cvs[i])
        if i < n_cvs - 1:
            handle = cvs[i] + 0.0
            handle[1] = cvs[i][1] * w + cvs[i + 1][1] * (1 - w)
            points.append(handle)
    return points


def print_curves_attrs():
    indices = []
    points = []
    widths = []

    np.array([1, 2, 3])

    for i in range(N_CURVES):
        n_segments = random.randint(N_SEQ_MIN, N_SEQ_MAX)
        n_cvs = n_cvs_for_segments(n_segments)

        n_points = n_points_for_segments(n_segments)
        indices.append(n_points)
        cvs = get_cvs(n_cvs)

        points += get_points(cvs)

        widths += np.linspace(WIDTH, 0.0, n_cvs).tolist()

    points = [(p[0], p[1], p[2]) for p in points]
    print(f"        int[] curveVertexCounts = {indices}")
    print(f"        point3f[] points = {points}")
    print(f"        float[] widths = {widths} (interpolation = \"varying\")")
    print('        uniform token basis = "bezier"')
    print('        uniform token type = "cubic"')
    print('        color3f[] primvars:displayColor = [(0, 0, 1)]')


if __name__ == '__main__':
    make_curves()
