from math import sqrt

from .config import H, R, W


def wall_time(x, y, dx, dy, walls, limit=1.0):
    """First ray parameter in [0, limit] on solids or border, else infinity."""
    t = float("inf")
    if dx:
        t = ((W if dx > 0 else 0) - x) / dx
    if dy:
        t = min(t, ((H if dy > 0 else 0) - y) / dy)
    # Cheap rejection for short bullet segments and the eight sensor rays.
    end = min(limit, t)
    x2, y2 = x + dx * end, y + dy * end
    left, right = (x, x2) if dx >= 0 else (x2, x)
    top, bottom = (y, y2) if dy >= 0 else (y2, y)
    for l, u, r, b in walls:
        if l > right or r < left or u > bottom or b < top:
            continue
        near, far = 0.0, min(limit, t)
        if dx:
            a, z = (l - x) / dx, (r - x) / dx
            near, far = max(near, min(a, z)), min(far, max(a, z))
            if near > far:
                continue
        elif not l <= x <= r:
            continue
        if dy:
            a, z = (u - y) / dy, (b - y) / dy
            near, far = max(near, min(a, z)), min(far, max(a, z))
        elif not u <= y <= b:
            continue
        if near <= far:
            t = near
    return t if t <= limit else float("inf")


def wall_impact(x, y, dx, dy, walls):
    """First contact in this segment. Mask 1 flips x, 2 flips y, 3 flips both."""
    eps = 1e-9
    inf = float("inf")
    tx = ((W if dx > 0 else 0) - x) / dx if dx else inf
    ty = ((H if dy > 0 else 0) - y) / dy if dy else inf
    best = min(tx, ty)
    mask = int(tx <= best + eps) | (2 if ty <= best + eps else 0)
    left, right = min(x,x+dx), max(x,x+dx)
    top, bottom = min(y,y+dy), max(y,y+dy)
    for l,u,r,b in walls:
        if l > right or r < left or u > bottom or b < top:
            continue
        # Intersect the two axis intervals. Ignore tangency and departing faces.
        if dx:
            ax, bx = ((l-x)/dx, (r-x)/dx) if dx>0 else ((r-x)/dx, (l-x)/dx)
        elif l < x < r:
            ax, bx = -inf, inf
        else:
            continue
        if dy:
            ay, by = ((u-y)/dy, (b-y)/dy) if dy>0 else ((b-y)/dy, (u-y)/dy)
        elif u < y < b:
            ay, by = -inf, inf
        else:
            continue
        enter = max(ax,ay)
        if enter < -eps or enter > best+eps or min(bx,by) <= enter+eps:
            continue
        axes = int(ax >= enter-eps) | (2 if ay >= enter-eps else 0)
        mask = axes if enter < best-eps else mask | axes
        best = min(best,enter)
    if best > 1+eps:
        return inf, 0
    return max(0.,min(1.,best)), mask


def hit_time(x, y, dx, dy, target, radius=R):
    x, y = x - target.x, y - target.y
    c = x * x + y * y - radius * radius
    if c <= 0:
        return 0.0
    a, b = dx * dx + dy * dy, x * dx + y * dy
    d = b * b - a * c
    if b >= 0 or d < 0:
        return float("inf")
    t = (-b - sqrt(d)) / a
    return t if t <= 1 else float("inf")


def blocked(x, y, walls):
    if not (R <= x <= W - R and R <= y <= H - R):
        return True
    for l, t, r, b in walls:
        if l - R < x < r + R and t - R < y < b + R:
            if (x - min(r, max(l, x))) ** 2 + (y - min(b, max(t, y))) ** 2 < R * R:
                return True
    return False
