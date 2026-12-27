"""Local patrol policy. Visible combat is delegated to the frozen V2 network."""
import math

from game.config import W, H, STEP_DISTANCE
from .tactical import ANGLE, TacticalAgent


class PatrolAgent(TacticalAgent):
    def __init__(self, path):
        super().__init__(path)
        self.reason = "巡逻 V4"

    def act(self, obs):
        if obs[14] or obs[27]:
            return super().act(obs)
        depth, center, amplitude, period, tilt = self.weights["patrol"].tolist()
        x, y, _, _, sn, cs, _, _, remain = obs[:9].tolist()
        x, y = x*W, y*H
        direction = 1 if x < W/2 else -1
        if min(x,W-x) > 150:
            return super().act(obs)
        goal = center + amplitude*math.sin((1-remain)*90*math.tau/period)
        dx = direction*(depth-min(x,W-x))
        dy = goal-y
        angle = math.atan2(tilt*(H/2-y)/160, direction)
        omega = math.remainder(angle-math.atan2(sn,cs), math.tau)/ANGLE
        norm = max(STEP_DISTANCE,math.hypot(dx,dy))
        return [dx/norm,dy/norm,max(-1.,min(1.,omega)),0.]


class SearchAgent(PatrolAgent):
    """After 18 seconds, explore cell centers using only measured cardinal rays."""
    def __init__(self, path):
        super().__init__(path)
        self.reason = "巡搜 V6"
        self.reset_search()

    def reset_search(self):
        self.visits = {}
        self.target = None
        self.age = 0

    def act(self, obs):
        from game.core import DIAG
        if obs[8] >= .8 or obs[14] or obs[27]:
            self.reset_search()
            return super().act(obs)
        x,y = float(obs[0])*W,float(obs[1])*H
        self.age += 1
        if self.target is None or self.age > 14:
            self.target = (int(x//80)*80+40,int(y//80)*80+40)
            self.age = 0
        if math.dist((x,y),self.target)<4:
            cx,cy = self.target
            self.visits[self.target] = self.visits.get(self.target,0)+1
            choices = [(cx+dx,cy+dy) for i,(dx,dy) in enumerate(
                       ((80,0),(0,80),(-80,0),(0,-80))) if obs[15+i*2]*DIAG>70]
            if choices:
                self.target = min(choices,key=lambda p:(self.visits.get(p,0),math.dist(p,(W/2,H/2))))
            self.age = 0
        dx,dy = self.target[0]-x,self.target[1]-y
        norm = max(STEP_DISTANCE,math.hypot(dx,dy))
        turn = math.remainder(math.atan2(dy,dx)-math.atan2(obs[4],obs[5]), math.tau)/ANGLE
        return [dx/norm,dy/norm,max(-1.,min(1.,turn)),0.]
