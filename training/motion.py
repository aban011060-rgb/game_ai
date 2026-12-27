"""Continuous movement heads trained on synthetic pursuit and orbit sequences."""
from datetime import datetime
import json
import torch
from torch import nn
from game.config import ROOT


def network(style):
    if style == "orbit":
        return nn.GRU(5,24,batch_first=True), nn.Sequential(nn.Linear(24,2),nn.Tanh())
    return nn.Sequential(nn.Linear(5,32),nn.Tanh(),nn.Linear(32,24),nn.Tanh()), nn.Sequential(nn.Linear(24,2),nn.Tanh())


def examples(style,n):
    # Target range, closing speed, lateral speed, nearest incoming shot and sidestep.
    t = torch.arange(24).view(1,-1)
    phase = torch.rand(n,1)*6.28
    dist = (torch.rand(n,1)*3+.5+torch.sin(phase+t*.12)).clamp(.32,4.)
    forward = torch.cos(phase+t*.12)
    lateral = torch.sin(phase*2+t*.17)
    threat = (t-torch.randint(0,24,(n,1))).abs().le(2).float()
    dodge = torch.sign(torch.randn(n,1))*threat
    x = torch.stack([dist/4,forward,lateral,threat,dodge],-1)
    orbit = style=="orbit"
    radial = ((dist-(2.15 if orbit else .82))*.95+.14*forward).clamp(-.85,.95)
    side = (.72 if orbit else .34)+.13*lateral
    y = torch.stack([radial*(1-.75*threat),side*(1-threat)+.95*dodge],-1)
    if orbit:
        for k in range(1,24):
            y[:,k] = .55*y[:,k-1]+.45*y[:,k]
    return x,y


def train():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    out = ROOT/"models"/datetime.now().strftime("motion_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    log = {}
    for style in ("press","orbit"):
        core,head = network(style)
        opt = torch.optim.Adam([*core.parameters(),*head.parameters()],lr=.008)
        def predict(x):
            z = core(x)
            return head(z[0] if style=="orbit" else z)
        for step in range(450):
            x,y = examples(style,64)
            loss = (predict(x)-y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x,y = examples(style,512)
            log[style] = float((predict(x)-y).square().mean())
        torch.save([core.state_dict(),head.state_dict()],out/(style+".pt"))
    (out/"metrics.json").write_text(json.dumps(dict(seed=71,updates=450,batch=64,length=24,synthetic_mse=log)))
    print(log)


if __name__=="__main__":
    train()
