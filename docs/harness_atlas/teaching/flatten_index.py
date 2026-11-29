"""Print the exact 3D -> 1D mapping used by m2b/mapping/voxel_map.py.

Run: python docs/harness_atlas/teaching/flatten_index.py
No Isaac, no project imports beyond NumPy.
"""
import numpy as np

def flat_of(ix, iy, iz, nx, ny, nz):
    return ix * (ny * nz) + iy * nz + iz

def ijk_of(flat, nx, ny, nz):
    iz = flat % nz
    rem = flat // nz
    return rem // ny, rem % ny, iz

# A tiny grid: 2 x-slices, 3 y-rows, 4 z-columns.
nx, ny, nz = 2, 3, 4
print(f"dims = ({nx}, {ny}, {nz}) -> {nx*ny*nz} cells")
print("flat  ijk")
for flat in range(nx * ny * nz):
    print(f"{flat:4d}  {ijk_of(flat, nx, ny, nz)}")

# The formula must agree with NumPy's C-order ravel for every cell.
for ix in range(nx):
    for iy in range(ny):
        for iz in range(nz):
            assert flat_of(ix, iy, iz, nx, ny, nz) == np.ravel_multi_index((ix, iy, iz), (nx, ny, nz))
print("formula == np.ravel_multi_index(order='C'): OK")

# Neighbour steps in flat index: z +1, y +nz, x +ny*nz.
print("step +z =", 1, " step +y =", nz, " step +x =", ny * nz)

# The real recorded map.
dims = (200, 150, 90)
ijk = (57, 75, 51)
flat = flat_of(*ijk, *dims)
print("real ijk", ijk, "-> flat", flat, "-> inverse", ijk_of(flat, *dims))
print("NumPy check:", np.ravel_multi_index(ijk, dims), np.unravel_index(flat, dims))
