"""Optional chat-completions tactics. Each tank has one outstanding request."""
import json
import math
import time
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Thread
from urllib.parse import urlsplit

from agents.assist import AssistedAgent
from agents.controllers import maze_graph
from game.config import W,H
from game.core import DIAG
from game.geometry import wall_time

SLOTS = ("api:A","api:B")
LABELS = {"push":"突进","orbit":"环绕","retreat":"撤退","guard":"守距"}
PROMPT = """You command one tank in a fictional top-down maze game. Decide the next few seconds.
Each tank may have five active shots, firing at most once per 0.1 seconds. Shots reflect
off walls for up to 7 seconds and can hit their shooter. Avoid your own returning shots.
Return only JSON with all four keys. tactic: push (close range), orbit (circle),
retreat (increase distance), or guard (hold medium range). flank: left or right.
fire: boolean permission to shoot when aligned. search: center, north, south, east or west
for navigation without sight. Coordinates in pixels, x east y south. Rays clockwise from east.
An absent opponent is unknown. Seek contact and avoid dead ends. Example:
{"tactic":"orbit","flank":"left","fire":true,"search":"center"}"""


@dataclass(frozen=True)
class Profile:
    endpoint: str
    model: str
    key: str = field(default="",repr=False)

    def __post_init__(self):
        u = urlsplit(self.endpoint)
        if (not u.hostname or u.username or u.password or u.query or u.fragment
            or not (u.scheme=="https" or (u.scheme=="http" and u.hostname in ("localhost","127.0.0.1","::1")))):
            raise ValueError("请填写 HTTPS 接口或本机 HTTP 接口，不要在地址中附带密钥")
        if not self.model or len(self.model)>160:
            raise ValueError("请填写模型 ID")


def request_plan(profile,state):
    import requests
    headers = {"Authorization":"Bearer "+profile.key} if profile.key else {}
    payload = dict(model=profile.model,messages=[dict(role="system",content=PROMPT),
                   dict(role="user",content=json.dumps(state,separators=(",",":")))],stream=False)
    if urlsplit(profile.endpoint).hostname=="api.deepseek.com":
        payload.update(thinking={"type":"disabled"},response_format={"type":"json_object"})
    with requests.post(profile.endpoint,headers=headers,json=payload,timeout=(4,12),
                       allow_redirects=False,stream=True) as response:
        if response.status_code!=200:
            raise ValueError("HTTP "+str(response.status_code))
        raw = response.raw.read(65537,decode_content=True)
        if len(raw)>65536:
            raise ValueError("响应过长")
        content = json.loads(raw)["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.partition("\n")[2].removesuffix("```").strip()
    plan = json.loads(content)
    if (plan["tactic"] not in LABELS or plan["flank"] not in ("left","right")
        or type(plan["fire"]) is not bool
        or plan["search"] not in ("center","north","south","east","west")):
        raise ValueError("无效动作")
    return {k:plan[k] for k in ("tactic","flank","fire","search")}


def worker(queue,profile,state):
    try:
        queue.put((request_plan(profile,state),""))
    except Exception as e:
        # Never propagate response bodies, request URLs or credentials to the UI.
        msg = str(e)
        import requests
        error = "返回内容不是有效战术"
        if isinstance(e,requests.RequestException):
            error = "连接失败或超时"
        if msg.startswith("HTTP ") and msg[5:].isdigit():
            error = msg
        queue.put((None,error))


class Steering:
    plan = None

    def act(self,obs):
        o = obs.tolist()
        dx,dy = o[9]*W,o[10]*H
        d = max(1.,math.hypot(dx,dy))
        tactic = self.plan["tactic"] if self.plan else "push"
        desired = {"push":65,"orbit":145,"guard":210,"retreat":360}[tactic]
        radial = max(-1.,min(1.,(d-desired)/85))
        side = {"push":.28,"orbit":.9,"guard":.18,"retreat":.42}[tactic]
        if self.plan and self.plan["flank"]=="left":
            side = -side
        scale = d*max(1.,math.hypot(radial,side))
        return [(dx*radial-dy*side)/scale,(dy*radial+dx*side)/scale,0,1]


class Commander(AssistedAgent):
    def __init__(self,profile,walls,seed):
        super().__init__(Steering(),walls,seed)
        self.profile = profile
        self.queue = SimpleQueue()
        self.status = "等待响应"
        self.calls = self.failures = 0
        self.failed_requests = self.fallbacks = 0
        self.sent = self.next_call = self.expiry = 0.
        self.pending = False
        self.turns = self.next_turn = 0

    def route_goal(self,o,x,y,dx,dy):
        # Follow the commander's search order even with full map visibility.
        plan = self.policy.plan
        if plan and plan["tactic"]!="push" and self.search_ticks>0:
            self.search_ticks -= 1
            return self.patrol(x,y)
        return super().route_goal(o,x,y,dx,dy)

    def patrol(self,x,y):
        if self.policy.plan is None:
            return super().patrol(x,y)
        target = {"center":(480,320),"north":(480,80),"south":(480,560),
                  "east":(880,320),"west":(80,320)}[self.policy.plan["search"]]
        if self.goal is None or math.dist((x,y),self.goal)<18:
            options = [p for p in maze_graph(self.walls) if math.dist((x,y),p)>100]
            self.goal = min(options,key=lambda p:math.dist(p,target))
        return self.goal

    def poll(self,obs):
        now = time.monotonic()
        if self.pending and not self.queue.empty():
            plan,error = self.queue.get()
            self.pending = False
            if now-self.sent>16:
                plan,error = None,"响应过期"
            self.policy.plan = plan
            self.goal = None
            if plan:
                self.search_ticks = 14
                self.status = LABELS[plan["tactic"]]+("" if plan["fire"] else "停火")
                self.failures = 0
                self.expiry = now+20
            else:
                self.status = error
                self.failed_requests += 1
                self.failures += 1
                if error in ("HTTP 401","HTTP 403","HTTP 404"):
                    self.failures = 3
        if self.policy.plan and now>self.expiry:
            self.policy.plan = None
            self.status = "指令过期"
        if self.pending and now-self.sent>16:
            self.pending = False
            self.failed_requests += 1
            self.policy.plan = None
            self.status = "响应超时"
            self.failures = 3
        if (not self.pending and now>=self.next_call and self.turns>=self.next_turn
                and self.calls<18 and self.failures<3):
            o = obs.tolist()
            x,y = o[0]*W,o[1]*H
            dx,dy = o[9]*W,o[10]*H
            state = dict(position=[round(x),round(y)],hp=round(o[6]*3),seconds=round(o[8]*90),
                         rays=[round(r*DIAG) for r in o[15:23]],bullet_visible=bool(o[27]),
                         last=self.policy.plan,enemy=None)
            if o[14]:
                state["enemy"] = dict(offset=[round(dx),round(dy)],hp=round(o[13]*3),
                                       clear=wall_time(x,y,dx,dy,self.walls)>1)
            self.sent,self.next_call,self.next_turn = now,now+3,self.turns+30
            self.calls += 1
            self.pending = True
            Thread(target=worker,args=(self.queue,self.profile,state),daemon=True).start()
    def act(self,obs):
        self.turns += 1
        had_plan = self.policy.plan is not None
        self.poll(obs)
        if had_plan and self.policy.plan is None:
            self.fallbacks += 1
        action = super().act(obs)
        if self.policy.plan and not self.policy.plan["fire"]:
            action[3] = 0
        self.reason = ("API "+self.status+" · "+self.reason.split(" · ")[0]
                       if self.policy.plan else "本地·"+self.status)
        return action
