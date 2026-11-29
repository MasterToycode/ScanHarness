"""Show why the map has exactly 26 viewing directions.

Run: python docs/harness_atlas/teaching/dir26.py
No Isaac, no project imports.
"""
import numpy as np

NEI = [
    (i, j, k)
    for i in (-1, 0, 1)
    for j in (-1, 0, 1)
    for k in (-1, 0, 1)
    if (i, j, k) != (0, 0, 0)
]
assert len(NEI) == 26

def kind(v):
    n = sum(c != 0 for c in v)
    return {1: "face", 2: "edge", 3: "corner"}[n]

for bit, v in enumerate(NEI):
    print(f"bit {bit:2d}  {v}  {kind(v)}")

from collections import Counter
print(Counter(kind(v) for v in NEI))

# Why the recorded cell got bit 21: nearest of the 26 bins wins.
cell = np.array([-0.85, 0.01, 0.63])
camera = np.array([0.5641656239121138, -0.5415727762460949, 0.7397503462580911])
d = camera - cell
d /= np.linalg.norm(d)
U = np.array(NEI, dtype=float)
U /= np.linalg.norm(U, axis=1, keepdims=True)
order = np.argsort(U @ d)[::-1]
print("camera-cell unit vector:", np.round(d, 4))
for idx in order[:3]:
    print(f"  bit {idx:2d} {NEI[idx]} dot={float(U[idx] @ d):.4f}")
