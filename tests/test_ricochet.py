import math
import tempfile
import unittest

from game.config import FPS, SHOT_SPEED
from game.core import Arena, Bullet
from game.replay import Recording, replay


def arena(team=False):
    g = Arena(team=team)
    g.walls = ()
    for i,t in enumerate(g.tanks):
        t.x,t.y,t.angle = 100,100+120*i,0
    return g


class RicochetTests(unittest.TestCase):
    def test_independent_capacity_and_rate(self):
        g = arena(True)
        fires = []
        for _ in range(40):
            fires.extend(e["frame"] for e in g.step({i:3 for i in g.alive})
                         if e["kind"]=="fire" and e["actor"]==0)
        self.assertEqual(fires,[1,49,97,145,193])
        self.assertEqual(len(g.bullets),20)
        self.assertTrue(all(g.ammo(i)==0 and g.observe(i)[7]==1 for i in range(4)))
        g.bullets[0].age = 5*FPS-1
        g.step({i:3 for i in g.alive})
        self.assertEqual([g.ammo(i) for i in range(4)],[1,0,0,0])
        g.step({i:3 for i in g.alive})
        self.assertEqual([t.shots for t in g.tanks],[6,5,5,5])

    def test_expiry_with_repeated_bounces(self):
        g = arena()
        g.bullets = [Bullet(0,100,500,SHOT_SPEED,0)]
        for frame in range(5*FPS):
            self.assertEqual(g.bullets[0].age,frame)
            g._shots()
        self.assertEqual(g.bullets,[])
        self.assertEqual(g.ammo(0),5)

    def test_mirrors_and_residual_distance(self):
        for walls,x,y,vx,vy,expected in [
            (((200,300,210,500),),198,400,240,180,(198,403,-240,180)),
            (((100,400,300,410),),180,399,240,180,(184,398,240,-180)),
            ((),958,638,240,240,(958,638,-240,-240)),
            (((200,400,220,420),),198,398,240,240,(198,398,-240,-240)),
            ((),959,320,360,0,(955,320,-360,0))]:
            g = arena()
            g.walls = walls
            b = Bullet(0,x,y,vx,vy)
            g.bullets = [b]
            g._shots()
            self.assertTrue(b.reflected)
            self.assertEqual((b.x,b.y,b.vx,b.vy),expected)
            self.assertEqual(math.hypot(b.vx,b.vy),math.hypot(vx,vy))

    def test_return_to_owner(self):
        g = arena()
        g.walls = ((160,0,174,160),)
        g.step({0:3,1:2})
        self.assertEqual(g.tanks[0].hp,3)
        self.assertFalse(g.observe(0)[27])
        g.step({0:2,1:2})
        self.assertTrue(g.observe(0)[27])
        events = g.step({0:2,1:2})
        self.assertIn("self_hit",[e["kind"] for e in events])
        self.assertEqual((g.tanks[0].hp,g.tanks[0].hits,g.ammo(0)),(2,0,5))
        self.assertEqual(g.reward(0),-2)

    def test_no_teammate_damage(self):
        g = arena(True)
        g.bullets = [Bullet(0,80,g.tanks[2].y,360,0,reflected=True)]
        g.step({i:2 for i in g.alive})
        self.assertEqual(g.tanks[2].hp,3)
        self.assertEqual(len(g.bullets),1)

    def test_new_and_archived_replay(self):
        for ricochet,own in [(False,False),(True,False),(True,True)]:
            g = Arena(seed=41)
            g.ricochet,g.self_damage = ricochet,own
            tape = Recording(g,["rule","rule"])
            if not own:
                del tape.data["self_damage"]
            for _ in range(20):
                g.step({0:3,1:3})
                tape.append([3,3],["",""])
                if g.done:
                    break
            if not g.done:
                tape.data["aborted"] = True
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(replay(tape.save(tmp)).snapshot(),g.snapshot())
