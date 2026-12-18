# Copyright (C) 2026 Simone Riva
#
# This file is part of Faddeeva-Function.
#
# This library is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License version 2.1, as published
# by the Free Software Foundation.
#
# This library is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this library; if not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: LGPL-2.1-only

# Regenerate (part of) the 40-digit reference: python3 tools/mkref.py data/ref_new.txt  (needs mpmath, numpy)
import mpmath as mp, numpy as np, random
mp.mp.dps=40
random.seed(1)
xs=sorted(set([0.0,1e-12,1e-6,1e-3,0.1,0.5,0.9,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,7.9,8.0,8.1,9,10,12,15,20,30,60,1e3]))
ys=[0.0,1e-14,1e-12,1e-10,1e-8,1e-6,1e-4,1e-3,5e-3,9.99e-3,1e-2,1.01e-2,3e-2,0.1,0.3,0.7,1,1.5,2,3,4,5,6,7,7.9,8.1,10,15,25,100,1e4]
pts=[]
for x in xs:
  for y in ys:
    for sx in (1,-1):
      for sy in (1,-1):
        pts.append((sx*x,sy*y))
for _ in range(6000):
  r=10**random.uniform(-3,2); th=random.uniform(-np.pi,np.pi)
  pts.append((r*np.cos(th),r*np.sin(th)))
pts=sorted(set(pts))
pts=[(x,y) for x,y in pts if y*y-x*x<600]
import sys
with open(sys.argv[1] if len(sys.argv)>1 else 'ref_mpmath.txt','w') as fo:
  for x,y in pts:
    z=mp.mpc(x,y); w=mp.exp(-z*z)*mp.erfc(-1j*z)
    fo.write('%.17g %.17g %s %s\n'%(x,y,mp.nstr(w.real,25),mp.nstr(w.imag,25)))
print(len(pts))
