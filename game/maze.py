"""Connected random arenas and the legacy generator for archived recordings."""

from functools import lru_cache
from random import Random

# Cells are 80 px wide except for the two spawn lanes, which are twice as wide.
# Generate the five left columns, then reflect them into the right half.
ROWS, COLS = 8, 5
CELL, HALF = 80, 7


@lru_cache(maxsize=16)
def legacy_maze(seed):
    rng = Random(seed)
    # A separator is identified by its adjacent cells. Start with the
    # outer spawn lane open along its entire height.
    parent = {(x, y): (x, y if x else 0) for x in range(COLS) for y in range(ROWS)}

    def root(p):
        while parent[p] != p:
            p = parent[p]
        return p

    # Reserve one crossing in every pair of rows. Each crossing has an
    # offset baffle before it, so opposing spawns cannot fire down one lane.
    gaps = {y + rng.randrange(2) for y in range(0, ROWS, 2)}
    baffles = {(rng.randrange(2, 6), y) for y in sorted(gaps)}
    edges = []
    for x in range(1, COLS):
        for y in range(ROWS):
            if (x + 1, y) not in baffles:
                edges.append(((x - 1, y), (x, y)))
            if y:
                edges.append(((x, y - 1), (x, y)))
    rng.shuffle(edges)
    closed = []
    for a, b in edges:
        if root(a) != root(b):
            parent[root(a)] = root(b)
        else:
            closed.append((a, b))

    # Open extra loops so a pursuit has multiple exits on each side.
    closed = closed[5:]
    vertical = baffles | {(6, y) for y in range(ROWS) if y not in gaps}
    horizontal = set()
    for (ax, ay), (x, y) in closed:
        if ax != x:
            vertical.add((x + 1, y))
        else:
            horizontal.add((y, x + 1))

    def runs(parts):
        for axis, start in sorted(parts):
            if (axis, start - 1) in parts:
                continue
            end = start + 1
            while (axis, end) in parts:
                end += 1
            yield axis * CELL, max(0, start * CELL - HALF), end * CELL + HALF

    walls = []
    for x, t, b in runs(vertical):
        b = min(640, b)
        walls.append((x - HALF, t, x + HALF, b))
        if x != 480:
            walls.append((960 - x - HALF, t, 960 - x + HALF, b))
    for y, l, r in runs(horizontal):
        if r > 480:
            walls.append((l, y - HALF, 960 - l, y + HALF))
        else:
            walls.extend(
                ((l, y - HALF, r, y + HALF), (960 - r, y - HALF, 960 - l, y + HALF))
            )
    return tuple(walls)


@lru_cache(maxsize=32)
def maze(seed):
    """Random spanning tree over all 96 cells, with extra openings for flanking."""
    rng = Random(seed)
    cells = [(x,y) for x in range(12) for y in range(8)]
    edges = [(a,b) for a in cells for b in ((a[0]+1,a[1]),(a[0],a[1]+1))
             if b[0]<12 and b[1]<8]
    rng.shuffle(edges)
    parent = {a:a for a in cells}

    def root(a):
        while parent[a]!=a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    walls = []
    for a,b in edges:
        u,v = root(a),root(b)
        if u!=v:
            parent[u] = v
            continue
        x,y = b[0]*CELL,b[1]*CELL
        w,h = (0,CELL) if a[0]!=b[0] else (CELL,0)
        walls.append((max(0,x-HALF),max(0,y-HALF),
                      min(960,x+w+HALF),min(640,y+h+HALF)))
    rng.shuffle(walls)
    return tuple(walls[rng.randint(16,30):])
