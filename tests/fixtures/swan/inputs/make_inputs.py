# SPDX-License-Identifier: Apache-2.0
"""Synthetic inputs for real SWAN runs (own data, no upstream files): a sloping bay."""

import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

# bottom: 41 x 21 points, 500 m apart; depth falls from 20 m (west) to 1 m (east)
nx, ny, d = 41, 21, 500.0
with (out / "bay.bot").open("w") as f:
    for j in range(ny):
        row = []
        for i in range(nx):
            depth = 20.0 - 19.0 * i / (nx - 1) + 0.5 * ((j - 10) / 10) ** 2
            row.append(f"{depth:7.2f}")
        f.write(" ".join(row) + "\n")

# output locations (x y per line; SWAN's point reader allows no comment lines)
points = [(2000, 5000), (8000, 5000), (14000, 5000), (18000, 2500), (18000, 7500)]
(out / "bay.loc").write_text("".join(f" {x}. {y}.\n" for x, y in points))

# triangle mesh (Triangle format) over the same bay: 21 x 11 nodes, 1000 m apart;
# boundary markers: 2 on the west side (wave boundary), 1 on the others
mx, my, h = 21, 11, 1000.0
nodes = []
for j in range(my):
    for i in range(mx):
        marker = 2 if i == 0 else (1 if i == mx - 1 or j in (0, my - 1) else 0)
        nodes.append((i * h, j * h, marker))
with (out / "baymesh.node").open("w") as f:
    f.write(f"{len(nodes)}  2  0  1\n")
    for k, (x, y, m) in enumerate(nodes, start=1):
        f.write(f"{k:6d} {x:12.2f} {y:12.2f} {m:3d}\n")
elems = []
for j in range(my - 1):
    for i in range(mx - 1):
        a = j * mx + i + 1
        b, c, e = a + 1, a + mx, a + mx + 1
        elems += [(a, b, e), (a, e, c)]  # counterclockwise
with (out / "baymesh.ele").open("w") as f:
    f.write(f"{len(elems)}  3  0\n")
    for k, (a, b, c) in enumerate(elems, start=1):
        f.write(f"{k:6d} {a:6d} {b:6d} {c:6d}\n")
print("wrote", sorted(p.name for p in out.iterdir()))
