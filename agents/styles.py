"""Two contrasting spectator policies. Navigation uses the public maze graph."""
import math
from .controllers import RuleAgent, maze_graph
from .tactical import TacticalAgent
from .motion import MotionFilter
from game.config import W,H,ROOT
from game.core import DIAG, RAYS
from game.geometry import wall_time


class DuelStyle:
    def __init__(self, seed, style, walls):
        self.walls = walls
        self.motion = MotionFilter()
        self.rush = style == "rush"
        self.nav = RuleAgent(seed, "chase" if self.rush else "kite", walls=walls)
        self.points = [p for p,edges in maze_graph(walls).items()
                       if len(edges)>= (2 if self.rush else 3)]
        self.points = self.points or list(maze_graph(walls))
        self.goal = None
        self.age = 0
        s = 11 if self.rush else 23
        self.net = TacticalAgent(ROOT/f"models/tactical_s{s}_v6_20261223_145103_004159/step_233472.npz")

    def act(self, obs):
        return self.motion.apply(self.decide(obs))

    def decide(self, obs):
        self.age += 1
        x,y = float(obs[0])*W,float(obs[1])*H
        dx,dy = float(obs[9])*W,float(obs[10])*H
        dist = math.hypot(dx,dy)
        visible = obs[14] and wall_time(x,y,dx,dy,self.walls)>1
        if not visible:
            if self.goal is None or math.dist((x,y),self.goal)<36 or self.age>85:
                options = [p for p in self.points if math.dist((x,y),p)>150]
                self.goal = self.nav.rng.choice(options or self.points)
                self.age = 0
            self.nav.goal = self.goal
            # Only the attacker closes on a known opponent behind cover.
            if not self.rush and obs[14]:
                obs = obs.copy()
                obs[9:15] = 0
            action = self.nav.act(obs)
            self.reason = "绕墙突进" if self.rush else "转移至路口"
            return action

        action = self.net.act(obs)
        if obs[27]:
            self.reason = "规避来弹"
        elif self.rush and dist>145:
            # Close diagonally to avoid charging straight down the firing line.
            flank = .65 if (self.age//8)%2 else -.65
            norm = dist*math.hypot(1,flank)
            action[:2] = [(dx-flank*dy)/norm,(dy+flank*dx)/norm]
            self.reason = "斜切压制"
        elif self.rush:
            self.reason = "近战绕射"
        else:
            # Keep a standoff band and reverse strafing direction periodically.
            radial = max(-1.,min(1.,(dist-235)/80))
            lateral = .65 if (self.age//14)%2 else -.65
            mx,my = radial*dx-lateral*dy,radial*dy+lateral*dx
            open_dirs = [v for i,v in enumerate(RAYS) if obs[15+i]*DIAG>33]
            if open_dirs:
                action[:2] = max(open_dirs,key=lambda v: v[0]*mx+v[1]*my)
            self.reason = "后撤放风筝" if dist<180 else "侧移狙击"
        if self.rush:
            from .forecast import space_move, steer
            mx,my = space_move(self,obs,dx,dy,*action[:2],135)
            action[:2] = steer(self,obs,x,y,dx,dy,True,mx,my)
        if action[3] and not obs[7]:
            self.reason += " · 开火"
        return action
