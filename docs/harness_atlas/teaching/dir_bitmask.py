"""Decode the uint32 direction mask used by m2b/mapping/voxel_map.py.

Run: python docs/harness_atlas/teaching/dir_bitmask.py
No Isaac, no project imports.
"""

# Same order as voxel_map._NEI26: i, then j, then k, skipping (0,0,0).
NEI = [
    (i, j, k)
    for i in (-1, 0, 1)
    for j in (-1, 0, 1)
    for k in (-1, 0, 1)
    if (i, j, k) != (0, 0, 0)
]
assert len(NEI) == 26

def set_bits(mask: int) -> list[int]:
    return [d for d in range(26) if (mask >> d) & 1]

def show(mask: int, label: str) -> None:
    bits = set_bits(mask)
    print(f"{label}: {mask}")
    print(f"  binary : {mask:026b}")
    print(f"  set bit: {bits}")
    print(f"  vectors: {[NEI[d] for d in bits]}")
    print(f"  count  : {len(bits)} -> done={int(len(bits) >= 2)}")

# Two real values read from step_0000/reconstruction/map_after.npz.
show(2097152, "one view from +X")
show(2359296, "two views from +X and (+X,-Y)")

# A patch is the bitwise OR of all its surface cells.
a, b, c = 1 << 21, 1 << 18, 1 << 13
patch = a | b | c
show(patch, "patch OR of three cells")
print("  patch direction_coverage =", len(set_bits(patch)) / 26)
