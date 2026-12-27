"""Short-horizon steering using only sensed shots, tank state and public terrain."""
from copy import copy
from math import hypot

from game.config import W,H,SPEED,SHOT_SPEED,R,BULLET_RADIUS,STEP_DISTANCE
from game.core import RAYS
from game.geometry import blocked,wall_time,wall_impact


def trajectory(x,y,vx,vy,walls):
    """Split a 0.4 s forecast at wall contacts, in 0.1 s decision units."""
    elapsed = 0.
    for _ in range(24):
        left = 4.-elapsed
        if left < 1e-8:
            return
        fraction,axes = wall_impact(x,y,vx*left,vy*left,walls)
        dt = left*min(1.,fraction)
        if dt>0:
            yield elapsed,elapsed+dt,x,y,vx,vy
        if not axes:
            return
        x,y = x+dt*vx,y+dt*vy
        elapsed += dt
        if axes&1:
            vx = -vx
        if axes&2:
            vy = -vy


def space_move(bot, obs, dx, dy, mx, my, preferred):
    """Break a close charge and use reload time to widen the angle."""
    d = max(1., hypot(dx, dy))
    if d > preferred + 60:
        return mx, my
    ux, uy = dx/d, dy/d
    side = ux*my - uy*mx
    if abs(side) < .2:
        side = ux*bot.motion.y - uy*bot.motion.x
    sign = 1 if side >= 0 else -1
    reload = obs[7] > .25
    radial = min(.45, (d-preferred)/60 - (.55 if reload else 0))
    radial = max(-1., min(radial, ux*mx + uy*my))
    lateral = sign * (.65 if radial < -.65 else .95)
    scale = max(1., hypot(radial, lateral))
    bot.reason = "后撤拉开" if radial < -.4 else "侧移换位"
    return (radial*ux-lateral*uy)/scale, (radial*uy+lateral*ux)/scale


def steer(bot,o,x,y,dx,dy,seen,mx,my):
    shots = []
    for j in (23,28,33):
        if not o[j+4]:
            break
        bx,by = o[j]*W,o[j+1]*H
        vx,vy = [(o[j+k+2]*(SPEED+SHOT_SPEED)+o[k+2]*SPEED)*.1 for k in (0,1)]
        if hypot(bx,by)<230:
            shots.extend(trajectory(x+bx,y+by,vx,vy,bot.walls))
    if not shots and not seen:
        return mx,my
    if not shots and not blocked(x+mx*32,y+my*32,bot.walls) and hypot(dx,dy)>100:
        return mx,my

    # Only walls within four decisions can block a predicted tank position.
    reach = 4 * STEP_DISTANCE + R
    nearby = [w for w in bot.walls if w[0]-reach <= x <= w[2]+reach
              and w[1]-reach <= y <= w[3]+reach]

    def score(move):
        a,b = move
        motion = copy(bot.motion)
        value = 1.7*(mx*a+my*b)+.6*(motion.x*a+motion.y*b)
        px,py = x,y
        miss = 100
        for tick in range(4):
            u,v,_,_ = motion.apply([a,b,0,0])
            sx,sy = u*STEP_DISTANCE,v*STEP_DISTANCE
            if blocked(px+sx,py,nearby):
                sx = 0
            if blocked(px+sx,py+sy,nearby):
                sy = 0
            if seen and hypot(px+sx-x-dx,py+sy-y-dy)<2*R:
                sx = sy = 0
            for start,end,bx,by,vx,vy in shots:
                lo,hi = max(0,start-tick),min(1,end-tick)
                if hi<=lo:
                    continue
                rx,ry = bx+(tick-start)*vx-px,by+(tick-start)*vy-py
                ux,uy = vx-sx,vy-sy
                t = max(lo,min(hi,-(rx*ux+ry*uy)/max(1e-9,ux*ux+uy*uy)))
                miss = min(miss,hypot(rx+t*ux,ry+t*uy))
            px += sx
            py += sy
        value += .07*hypot(px-x,py-y)
        if seen:
            ex,ey = x+dx-px,y+dy-py
            if wall_time(px,py,ex,ey,bot.walls)<=1:
                value -= .1 if o[7] or hypot(dx,dy)<120 else 1.6
            value += .045 * (min(170,hypot(ex,ey))-min(170,hypot(dx,dy)))
            value += .9*abs(a*dy-b*dx)/max(1,hypot(dx,dy))
        return value - 10*(miss<R+BULLET_RADIUS) - .36*max(0,25-miss)

    best = max([(mx,my),*RAYS,(0.,0.)],key=score)
    if best!=(mx,my):
        bot.reason = "预判躲弹" if shots else "绕障侧移"
    return best
