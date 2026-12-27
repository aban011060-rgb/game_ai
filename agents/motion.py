"""Rate limits for live commands and two learned continuous movement policies."""
import math
from game.config import W,H,SPEED,SHOT_SPEED,ROOT
from game.core import decode


class MotionFilter:
    def __init__(self):
        self.x = self.y = self.turn = 0.
        self.intent = None
        self.age = 0

    def apply(self, action):
        x,y,turn,fire = decode(action)
        # Require a sustained reversal. A single opposing command must not
        # reverse a tank that is still moving at full speed.
        if self.intent and x*self.intent[0]+y*self.intent[1]<-.2 and self.age<3:
            x,y = self.intent
        else:
            if not self.intent or x*self.intent[0]+y*self.intent[1]<.35:
                self.age = 0
            self.intent = (x,y)
        self.age += 1
        dx,dy = x-self.x,y-self.y
        gain = min(.62,.46/max(.001,math.hypot(dx,dy)))
        self.x += gain*dx
        self.y += gain*dy
        if abs(turn)<.075:
            turn = 0.
        self.turn += max(-.45,min(.45,turn-self.turn))
        return [self.x,self.y,self.turn,fire]


class Movement:
    def __init__(self, style, seed):
        import torch
        from training.motion import network
        self.style = style
        self.side = 1 if seed%2 else -1
        self.hidden = None
        path = ROOT/"models/motion_20261223_154230_687246"/(style+".pt")
        self.core,self.head = network(style)
        for module,state in zip((self.core,self.head),torch.load(path,map_location="cpu",weights_only=True)):
            module.load_state_dict(state)
            module.eval()

    def act(self,obs):
        import torch
        o = obs.tolist()
        if not o[14]:
            self.hidden = None
            return [0,0,0,0]
        dx,dy = o[9]*W,o[10]*H
        d = max(1.,math.hypot(dx,dy))
        a,b = dx/d,dy/d
        vx,vy = 2*o[11]+o[2],2*o[12]+o[3]
        threat = dodge = 0.
        if o[27]:
            bx,by = o[23]*W,o[24]*H
            fx,fy = [(o[j+25]*(SHOT_SPEED+SPEED)+o[j+2]*SPEED)/SHOT_SPEED for j in range(2)]
            if 0<-(bx*fx+by*fy)<165 and abs(bx*fy-by*fx)<35:
                threat = 1.
                dodge = 1. if (bx*b-by*a)*self.side>=0 else -1.
        with torch.inference_mode():
            x = torch.tensor([[[min(1.,d/400),a*vx+b*vy,(a*vy-b*vx)*self.side,threat,dodge]]])
            if self.style=="orbit":
                z,self.hidden = self.core(x,self.hidden)
            else:
                z = self.core(x)
            f,s = self.head(z)[0,0].tolist()
        scale = max(1.,math.hypot(f,s))
        return [(a*f-b*s*self.side)/scale,(b*f+a*s*self.side)/scale,0,1]
