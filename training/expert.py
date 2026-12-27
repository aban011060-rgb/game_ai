"""Training-only demonstrations, computed from the same observation as the student."""
import numpy as np
from agents.tactical import command, features


def label(m, g):
    err, predicted, drift, lead, _, _, span, seen, cd, dist = g.tolist()
    turn = max(-1.,min(1., err + .85*lead + drift))
    fire = bool(seen and abs(predicted) < min(.65,.92*span+.055))
    scores = []
    for row in m.tolist():
        fwd, side, lateral, ray, room, speed, _, _, diag, threat, eta, offset, cross, miss, _ = row
        if seen:
            approach = max(-.65,min(1.8,(dist-.22)*5.5))
            score = approach*fwd+.77*lateral+.23*side+.28*speed
        else:
            score = 1.15*fwd+.60*speed+.18*side
        if threat and offset < .65:
            score += (4.0*miss+1.3*cross) * min(1.,(.7-eta)*3)
        score += .30*ray + .45*room - 3.0*(room < .15) - 1.7*(ray < .14)
        scores.append(score)
    return int(np.argmax(scores)), turn, float(fire)


class Teacher:
    reason = "训练示范"

    def act(self, obs):
        return command(*label(*features(obs)))
