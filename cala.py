#!/usr/bin/python

import math

def f(v):
    return math.factorial(v) * 1.0

for i in range(1,6):
    n = 69
    d = n - i
    p = 26
    print f(n) / f(d) / f(i) * p

print
jp = 292201338

jp /= 26.0
print jp

jp /= 69.0
print jp

jp /= 68.0
print jp

print (f(69 - 5) * f(5)) / (f(69)*26)
print (f(69)*26) /(f(69 - 5) * f(5))
