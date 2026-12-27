"""Local residual policy over frozen tactical networks."""
import math

from game.config import W, H, SPEED
from game.core import RAYS
from .tactical import ANGLE, DT, TacticalAgent, features, forward, command


class RefinedAgent(TacticalAgent):
    def __init__(self, path):
        super().__init__(path)
        self.reason = "战术 V3"

    def act(self, obs):
        m, g = features(obs)
        scores = forward(self.weights, "move", m).ravel()
        turn, fire = forward(self.weights, "gun", g)
        if not g[7]:
            return command(scores.argmax(), turn, False)
        close, far, orbit, inertia, evade, lead, drift, width, blend = self.weights["residual"].tolist()
        d = float(g[9])
        scores += ((close + (far-close)*d)*m[:,0] + orbit*m[:,2] +
                   inertia*m[:,5] + evade*m[:,9]*m[:,13])
        move = int(scores.argmax())
        # The gun fires before rotation. Predict the next bearing using the
        # selected heading, not the previous velocity when changing direction.
        x, y, vx, vy, sn, cs = obs[:6].tolist()
        dx, dy, rvx, rvy = obs[9:13].tolist()
        dx, dy = dx*W, dy*H
        a, b = RAYS[move]
        theta = math.atan2(dy, dx)
        future = math.atan2(dy+(2*rvy+vy-b)*SPEED*DT, dx+(2*rvx+vx-a)*SPEED*DT)
        err = math.remainder(theta-math.atan2(sn,cs), math.tau)/ANGLE
        target = err + lead*float(g[3]) + drift*math.remainder(future-theta,math.tau)/ANGLE
        turn = blend*max(-1., min(1., target)) + (1-blend)*turn
        return command(move, turn, abs(err+lead*g[3]) < width*g[6])
