import math
from math import pi, sqrt, log, fabs

e = math.exp(-8)
e2 = math.exp(-16)
s = -pi / 64 * (-8 * e * sqrt(64 * e2 + 1)
                + 8 * sqrt(65)
                + log(fabs((sqrt(64 * e2 + 1) - 8 * e) / (sqrt(65) - 8))))
print(s)

s = pi * (16 * sqrt(65) + log((sqrt(65) + 8) / (sqrt(65) - 8)))
print(s)

s = -pi / 64 * (8 * e * sqrt(64 * e2 + 1) - 8 * sqrt(65) + log(
    (sqrt(64 * e2 + 1) + 8 * e) / (sqrt(65) + 8)))
print(s)

