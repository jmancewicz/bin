#!/usr/bin/python

import sys

a = sys.argv[1].split()
a1 = int(a[0], base=2)
o = a[1]
a2 = int(a[2], base=2)

result = {
  '|': lambda : a1 | a2,
  '&': lambda : a1 & a2,
  '^': lambda : a1 ^ a2,
  '>>': lambda : a1 >> a2,
  '<<': lambda : a1 << a2
}[o]()

#print sys.argv[1], '=', "{0:b}".format(result)

result = (a1 & (a1 - 1))
print sys.argv[1], '=', "{0:b}".format(result)

for n in xrange(0,1025):
    result = (n & (n - 1))
#    print "{0:b}".format(n), "{0:b}".format(n-1), "{0:b}".format(result), n, n-1, bool(result), n
    if (not bool(result)):
        print n

print 1 * (1.0/2 ^ 1) + 0 * (1.0/2 ^ 2) + 1 * (1.0/2 ^ 3)
print 1 * (2 ^ 1)
