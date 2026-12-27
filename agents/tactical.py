"""Direction-equivariant movement and turret networks. Only the local duel vector is used."""
import json
import math
from pathlib import Path

import numpy as np
from game.config import H, W, R, SHOT_SPEED, SPEED, TURN, SUBSTEPS, FPS, VERSION
from game.core import DIAG, RAYS

DT = SUBSTEPS / FPS
ANGLE = math.radians(TURN) * DT
MOVE_DIM, GUN_DIM = 15, 10
FORMAT = "duel-local-v2"


def features(obs):
    """Transform eight possible travel directions into the same local coordinate system."""
    if obs.shape != (38,):
        raise ValueError("战术策略只接受 38 维双人观测")
    o = obs.tolist()
    x, y = o[0]*W, o[1]*H
    vx, vy = o[2]*SPEED, o[3]*SPEED
    seen = o[14]
    if seen:
        dx, dy = o[9]*W, o[10]*H
        ex, ey = o[11]*2*SPEED+vx, o[12]*2*SPEED+vy
    else:
        # A public reference point for patrol. No maze, opponent state or seed.
        dx, dy = W/2-x, H/2-y
        ex = ey = 0.
    dist = max(1., math.hypot(dx,dy))
    ux, uy = dx/dist, dy/dist
    theta = math.atan2(dy, dx)
    err = math.remainder(theta-math.atan2(o[4],o[5]), math.tau)
    # Angular lead under constant target velocity; relative change over one decision.
    lead = math.asin(max(-1., min(1., (ux*ey-uy*ex)/SHOT_SPEED)))
    drift = math.atan2((ey-vy)*DT+dy, (ex-vx)*DT+dx)
    delta = math.remainder(drift-theta, math.tau) if seen else 0.
    span = math.asin(min(1., R/dist))
    def scale(z):
        return max(-2., min(2., z/ANGLE))
    gun = [scale(err), scale(err+lead), scale(delta), scale(lead),
           scale(abs(err)), scale(abs(err+lead)), scale(span), seen, o[7], min(dist/300,1.)]

    # Project the nearest incoming threat onto the axis perpendicular to its flight.
    tx = ty = eta = clearance = 0.
    for j in (23, 28, 33):
        if not o[j+4]:
            break
        a,b = o[j]*W, o[j+1]*H
        fx = (o[j+2]*(SPEED+SHOT_SPEED)+vx)/SHOT_SPEED
        fy = (o[j+3]*(SPEED+SHOT_SPEED)+vy)/SHOT_SPEED
        t = -(a*fx+b*fy)/SHOT_SPEED
        miss = a*fy-b*fx
        if 0 < t < .65 and abs(miss) < 45 and (not eta or t < eta):
            tx, ty, eta, clearance = -fy, fx, t, miss
    rays = [min(1., max(0., (v*DIAG-R)/80)) for v in o[15:23]]
    moves = []
    for k,(a,b) in enumerate(RAYS):
        along = a*ux+b*uy
        across = b*ux-a*uy
        dodge = a*tx+b*ty
        lateral = clearance+dodge*SPEED*min(.2, eta)
        # The same network scores all directions, including diagonals.
        moves.append([along, across, abs(across), rays[k],
                      min(rays[k], rays[k-1], rays[(k+1)%8]) if k%2 else rays[k],
                      a*o[2]+b*o[3], seen, min(dist/300,1.), float(k%2),
                      float(eta>0), eta, abs(clearance)/45, abs(dodge),
                      min(1.,abs(lateral)/30), (ex*a+ey*b)/SPEED])
    return np.asarray(moves, np.float32), np.asarray(gun, np.float32)


def command(move, turn, fire):
    a, b = RAYS[int(move)]
    return [a, b, float(max(-1.,min(1.,turn))), float(int(fire))]


def forward(params, prefix, x):
    for layer in (0, 2, 4):
        key = f"{prefix}.{layer}"
        x = x @ params[key+".weight"].T + params[key+".bias"]
        if layer != 4:
            x = np.tanh(x)
    return x


class TacticalAgent:
    """Portable feed-forward policy. Teacher labels are not used during inference."""
    reason = "战术 PPO"

    def __init__(self, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if (meta["version"],meta["policy"],meta["obs"],meta["continuous"]) != (VERSION,FORMAT,38,True):
            raise ValueError("战术模型的版本或空间不匹配")
        with np.load(path,allow_pickle=False) as data:
            self.weights = {k:data[k] for k in data.files}
        self.reason = "示范预训练" if meta["stage"] == "imitation" else "战术 PPO"

    def act(self, obs):
        move, gun = features(obs)
        scores = forward(self.weights,"move",move)
        turn, fire = forward(self.weights,"gun",gun)
        return command(scores.argmax(),turn,fire>0)
