"""A tight string as a chain of straight pieces that are joined where they touch something.

The string takes the shortest way from support to support. It comes to a new support
only by sweeping over it, and leaves one only where it runs past it almost straight.
Which way it turns round a support is remembered, as it cannot pass through a finger.
Every piece only pulls. Skin holds a wrapped string back, and the more it is wrapped
the better, so the pull on both sides of a support differs by a limited factor.
"""
from itertools import product

import numpy as np

GRIP = .6           # friction of string on skin. Typical for fabric, not measured on a player
BEARING = 1.15      # the pull on both sides of a running axle differs by this factor at most
AIM = .3            # a load below this share of the weight of a body is not judged more strictly
TURNED = .5         # a string bent at least this much is on a definite side of its support, radians


def nnls(a, b):
    """Least squares with no negative unknowns, after Lawson and Hanson."""
    count = a.shape[1]
    square,goal = a.T@a+1e-9*np.eye(count),a.T@b
    x,used = np.zeros(count),np.zeros(count,bool)
    for _ in range(3*count+10):
        slope = np.where(used,-1,goal-square@x)
        best = int(slope.argmax())
        if slope[best] < 1e-9:
            break
        used[best] = True
        while used.any():
            new = np.zeros(count)
            new[used] = np.linalg.solve(square[np.ix_(used,used)],goal[used])
            if (new[used] > 0).all():
                x = new
                break
            low = used&(new <= 0)
            x = x+np.min(x[low]/np.maximum(x[low]-new[low],1e-12))*(new-x)
            used &= x > 1e-12
            x[~used] = 0
    return x


def directions(points):
    """Unit vectors along the pieces of a string."""
    way = np.diff(points,axis=0)
    return way/np.maximum(np.linalg.norm(way,axis=1),1e-9)[:,None]


def turns(points):
    """Signed angle by which the string turns at every inner support, in radians."""
    way = directions(points)
    a,b = way[:-1],way[1:]
    return np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1))


def crossed(before, after):
    """Supports at which a tight string would have passed from one side to the other through the support."""
    far = (abs(before) > TURNED)&(abs(after) > TURNED)
    # Past half a turn the sign changes while the string stays where it is.
    return int((far&(before*after < 0)&(abs(before)+abs(after) < np.pi)).sum())


def sweep(points, j):
    """How far support j lies from the straight piece that runs without it."""
    a,b,at = points[j-1],points[j+1],points[j]
    way = b-a
    share = np.clip((at-a)@way/max(way@way,1e-12),0,1)
    return float(np.linalg.norm(at-a-share*way))


def patterns(names, points, bodies, grip=GRIP):
    """Every way in which the pull can differ along the string as far as grip allows. All others are mixtures."""
    wrapped = np.arccos(np.clip((directions(points)[:-1]*directions(points)[1:]).sum(1),-1,1))
    most = [BEARING if name in bodies else np.exp(grip*angle) for name,angle in zip(names[1:-1],wrapped)]
    rows = np.array([np.cumprod([1,*(m**s for m,s in zip(most,signs))]) for signs in product((1,-1),repeat=len(most))])
    return (rows/rows.max(1,keepdims=True)).T


def explain(names, points, loads, grip=GRIP):
    """Share of the force on every body that a tight string on this route cannot give.

    `loads` holds for every body the force that its motion needs, in units of its weight, and its mass.
    Returns the share for each body that the string meets or misses, and the pull in every piece in newtons.
    """
    way = directions(points)
    parts = {}
    for name,(need,mass) in loads.items():
        pair = np.zeros((2,len(way)))
        for j,other in enumerate(names):
            if other == name:
                if j:
                    pair[:,j-1] -= way[j-1]
                if j < len(way):
                    pair[:,j] += way[j]
        parts[name] = pair/(mass*9.81),np.asarray(need,float)
    if not parts:
        return {},np.zeros(len(way))
    mix = patterns(names,points,loads.keys()|{"Y0","CW"},grip)
    pull = mix@nnls(np.vstack([a for a,_ in parts.values()])@mix,np.concatenate([b for _,b in parts.values()]))
    return {name:min(1.,float(np.linalg.norm(a@pull-b)/max(np.linalg.norm(b),AIM))) for name,(a,b) in parts.items()},pull
