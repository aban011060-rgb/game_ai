"""Optional live-game assistance for legacy 1v1 policies. No training changes."""
import math
from collections import deque
from random import Random

from agents.controllers import maze_direction, maze_graph
from agents.motion import MotionFilter
from game.config import FPS, H, R, SHOT_SPEED, SPEED, STEP_DISTANCE, SUBSTEPS, TURN, W
from game.core import RAYS, decode
from game.geometry import blocked, wall_time

DT = SUBSTEPS / FPS
ROTATION = math.radians(TURN) * DT


class AssistedAgent:
    def __init__(self, policy, walls, seed):
        self.predictive = True
        self.policy = policy
        self.motion = MotionFilter()
        self.walls = walls
        self.rng = Random(seed)
        self.history = deque(maxlen=7)
        self.goal = None
        self.hidden = self.escape = self.ready = 0
        self.last_seen = None
        self.trail = deque(maxlen=32)
        self.commit = 0
        self.vector = None
        self.reason = "模型控制"

    def patrol(self, x, y):
        if self.goal is None or math.dist((x,y),self.goal)<18:
            # Seek central junctions first, then vary the route for each player.
            options = [p for p,edges in maze_graph(self.walls).items()
                       if len(edges)>=2 and math.dist(p,(W/2,H/2))<210
                       and math.dist(p,(x,y))>80]
            self.goal = self.rng.choice(options or list(maze_graph(self.walls)))
        return self.goal

    def route_goal(self,o,x,y,dx,dy):
        if self.commit and not self.last_seen:
            return self.patrol(x,y)
        return (x+dx,y+dy) if o[14] else self.last_seen or self.patrol(x,y)

    def act(self, obs):
        mx,my,turn,fire = decode(self.policy.act(obs))
        o = obs.tolist()
        x,y = o[0]*W,o[1]*H
        dx,dy = o[9]*W,o[10]*H
        theta = math.atan2(o[4],o[5])
        seen = bool(o[14]) and wall_time(x,y,dx,dy,self.walls)>1
        self.history.append((x,y))
        self.trail.append((x,y))
        if len(self.trail)==32 and all(math.dist(p,(x,y))<95 for p in self.trail):
            self.commit = self.rng.randint(13,26)
            self.trail.clear()
            self.goal = None
        self.commit = max(0,self.commit-1)
        stuck = len(self.history)==7 and all(math.dist(p,(x,y))<18 for p in self.history)
        if stuck:
            self.escape = 9
            self.history.clear()
            self.goal = None
        self.reason = "模型走位"
        if not seen:
            self.hidden += 1
            self.ready = 0
            if self.last_seen and (self.hidden>24 or math.dist((x,y),self.last_seen)<20):
                self.last_seen = None
            goal = self.route_goal(o,x,y,dx,dy)
            mx,my = maze_direction(self.walls,x,y,goal)
            norm = max(STEP_DISTANCE,math.hypot(mx,my))
            mx,my = mx/norm,my/norm
            self.reason = "搜索路口" if goal==self.goal else "绕墙接敌"
            self.escape = max(self.escape-1,0)
            self.vector = None
            if mx or my:
                bearing = math.atan2(my,mx)
                if self.last_seen:
                    bearing = math.atan2(self.last_seen[1]-y,self.last_seen[0]-x)
                turn = math.remainder(bearing-theta,math.tau)/ROTATION
            fire = False
        else:
            self.hidden = 0
            self.last_seen = (x+dx,y+dy)
            self.goal = None
            dist = max(1.,math.hypot(dx,dy))
            if self.commit and dist>245 and not blocked(x+dx*STEP_DISTANCE/dist,y+dy*STEP_DISTANCE/dist,self.walls):
                mx,my = dx/dist,dy/dist
                self.reason = "打破僵持"
            elif self.escape or blocked(x+mx*STEP_DISTANCE,y+my*STEP_DISTANCE,self.walls):
                if stuck or not self.escape or self.vector is None:
                    sign = self.rng.choice((-1,1))
                    def score(v):
                        a,b = v
                        room = sum(not blocked(x+a*d,y+b*d,self.walls) for d in (STEP_DISTANCE*k for k in range(1,5)))
                        return 2*room + (sign*(dx*b-dy*a)-.5*(dx*a+dy*b))/dist
                    self.vector = max(RAYS,key=score)
                mx,my = self.vector
                self.escape = max(0,self.escape-1)
                self.reason = "侧移脱困"
            from .forecast import space_move
            mx,my = space_move(self,o,dx,dy,mx,my,180)
            # Fire precedes rotation in Arena. Gate on the actual barrel angle.
            vx,vy = (2*o[11]+o[2])*SPEED,(2*o[12]+o[3])*SPEED
            lead = math.asin(max(-1.,min(1.,(dx*vy-dy*vx)/(dist*SHOT_SPEED))))
            error = math.remainder(math.atan2(dy,dx)+lead-theta,math.tau)
            if abs(error-turn*ROTATION)>abs(error)*.7:
                turn = error/ROTATION
            self.ready = self.ready+1 if not o[7] else 0
            fire = (not o[7] and (fire or self.ready>=3)
                    and abs(error)<math.asin(min(1.,R/dist))
                    and wall_time(x,y,math.cos(theta),math.sin(theta),self.walls,dist-R)>dist-R)
            if fire:
                self.reason += " · 开火"
        if self.predictive:
            from .forecast import steer
            mx,my = steer(self,o,x,y,dx,dy,seen,mx,my)
        return self.motion.apply([mx,my,max(-1.,min(1.,turn)),int(fire)])
