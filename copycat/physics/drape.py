"""Let a strand without load fall, trail and whip until it is pulled taut again.

Its material is conserved: what was paid out between two supports before the
strand went slack is still there while they approach each other.
"""
import numpy as np

from copycat.physics.forces import GRAVITY

NODES = 25
# Integration steps in one exposure and length corrections in each of them.
SUBSTEPS,PASSES = 12,40
# Share of the speed through the air that a light cord loses per second.
DRAG = 6.
# A straight strand needs a hint of a bow to know which way to buckle.
SEED = .002


def resample(xyz, u):
    """Positions at the given shares of the arc length."""
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    return np.column_stack([np.interp(u*s[-1],s,xyz[:,k]) for k in range(3)])


def constrain_length(p, rest):
    """Each link may shorten freely but never stretch. Both ends stay put."""
    for _ in range(PASSES):
        for first in (0,1):
            a,b = p[first:-1:2],p[first+1::2]
            link = b-a
            size = np.linalg.norm(link,axis=1)
            fix = link*(np.maximum(0,size-rest)/np.maximum(size,1e-12)/2)[:,None]
            a += fix
            b -= fix
            # A fixed end leaves the whole correction to its neighbour.
            if first == 0:
                b[0] -= fix[0]
                a[0] -= fix[0]
            if (len(p)-first)%2 == 0:
                a[-1] += fix[-1]
                b[-1] += fix[-1]


def drape(shapes, times, lengths, side):
    """Verlet motion of one slack strand between two tracked ends.

    shapes: the taut strand in each exposure, the first still under load.
    lengths: material between the ends. side: where the strand last bowed to.
    """
    u = np.linspace(0,1,NODES)
    taut = [resample(np.asarray(shape,float),u) for shape in shapes]
    p = taut[0]+SEED*np.sin(np.pi*u)[:,None]*side
    speed = (taut[1]-taut[0])/(times[1]-times[0])
    out = []
    gravity = np.array([*GRAVITY,0.])
    for i in range(1,len(taut)):
        dt = (times[i]-times[i-1])/SUBSTEPS
        for step in range(1,SUBSTEPS+1):
            x = step/SUBSTEPS
            old = p.copy()
            speed = speed*np.exp(-DRAG*dt)+gravity*dt
            p = p+speed*dt
            p[[0,-1]] = (1-x)*taut[i-1][[0,-1]]+x*taut[i][[0,-1]]
            constrain_length(p,((1-x)*lengths[i-1]+x*lengths[i])/(NODES-1))
            speed = (p-old)/dt
        out.append(p.copy())
    return out
