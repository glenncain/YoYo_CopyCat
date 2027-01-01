"""Read the pull in each strand from how the yo-yo and the counterweight move.

Nothing but gravity, the cord and a hand can accelerate them. Subtract gravity
from the tracked acceleration and the rest must come from the strands that meet
the body, each of which can only pull along itself. Where no such pull explains
the motion, the body is held, resting, or on a wrong route: leave it unread.
"""
from typing import NamedTuple

import numpy as np

from copycat.motion import CATALOG, DIVISIONS, ball_profile, material_pins
from copycat.physics.collision import ball_radius
from copycat.physics.cord import anchor

GRAVITY = np.array([0.,-9.81])
# Seconds on either side of the local cubic. Wider windows flatten real whips.
SPAN = .1
# The points this close to the rim of a visited ball belong to its groove.
RIM = .002
# A step this much shorter than both of its neighbours is a repeated frame.
FROZEN = .1
# Largest share of the required force that the strands may leave unexplained.
UNREAD = .4
# Less than this share of the weight of the yo-yo leaves a strand slack.
SLACK = .2
# Bearings and fingers pass the pull on. Both only guide the solution where
# the motion says nothing, such as between two fingers.
BEARING,FINGER = .3,.05


class Forces(NamedTuple):
    """One cord in one exposure. Strand j runs between pins[j] and pins[j+1]."""
    pins: list
    pull: list  # newtons, or None where the motion cannot tell


def usable(points, scores):
    """Exposures with a tracked position that belongs to their own time."""
    good = np.array([score != 0 for score in scores])
    step = np.diff(points,axis=0)
    size = np.linalg.norm(step,axis=1)
    for i in range(1,len(points)-1):
        # A repeated video frame holds a moving body still, and then it jumps on.
        before = step[i-2] if i > 1 else step[i]
        if size[i-1] < FROZEN*min(np.linalg.norm(before),size[i]) and before@step[i] > 0:
            good[i] = False
    return good


def acceleration(points, times, good):
    """Second derivative of a local cubic. Exposures without one are not a number."""
    out = np.full_like(points,np.nan)
    if len(points) < 5:
        return out
    half = max(2,round(SPAN/float(np.median(np.diff(times)))))
    for i in np.flatnonzero(good):
        lo = min(max(0,i-half),max(0,len(points)-2*half-1))
        rows = lo+np.flatnonzero(good[lo:lo+2*half+1])
        if len(rows) < 5:
            continue
        out[i] = 2*np.linalg.lstsq(np.vander(times[rows]-times[i],4),points[rows],rcond=None)[0][1]
    return out


def nonnegative(a, b):
    """Least squares for a handful of strands that pull but never push."""
    active = np.ones(a.shape[1],bool)
    x = np.zeros(a.shape[1])
    while active.any():
        x[:] = 0
        x[active] = np.linalg.lstsq(a[:,active],b,rcond=None)[0]
        if (x >= 0).all():
            break
        active &= x > 0
    return np.maximum(x,0)


def leaving(xyz, pin, step, stop, center, radius):
    """Image direction of a strand where it clears the body it hangs on."""
    j = pin+step
    while j != stop and np.linalg.norm(xyz[j]-center) < radius:
        j += step
    way = (xyz[j]-center)[:2]
    size = np.linalg.norm(way)
    return way/size if size > 1e-6 else np.zeros(2)


def read_forces(frames, index, division):
    """Newton's second law for the bodies on one cord, one exposure at a time."""
    if DIVISIONS[division]["freeEnd"]:
        # The inertia of a loose tail, left out here, is what pulls in 4A.
        pins = [material_pins(f["strings"][index]) for f in frames]
        return [Forces(row,[None]*(len(row)-1)) for row in pins]
    times = np.array([f["t"] for f in frames],float)
    tracks = {f"Y{k}":([f["balls"][k] for f in frames],[f["confidence"][k] if f.get("confidence") else None for f in frames],
                       ball_profile(division)["massGrams"],ball_radius(division))
              for k in range(len(frames[0]["balls"]))}
    if frames[0].get("weight") is not None:
        spec = CATALOG["counterweight"]
        tracks["CW"] = [f["weight"] for f in frames],[f.get("weightConfidence") for f in frames],spec["massGrams"],spec["diameterMm"]/2000
    bodies = {}
    for name,(track,scores,grams,radius) in tracks.items():
        track = np.array(track,float)
        motion = acceleration(track[:,:2],times,usable(track[:,:2],scores))
        bodies[name] = track,motion,grams/1000,radius+RIM
    return [_balance(f,index,i,bodies) for i,f in enumerate(frames)]


def _balance(frame, index, i, bodies):
    path = frame["strings"][index]
    xyz = np.array([anchor(frame,key) for key in path],float)
    pins = material_pins(path)
    count = len(pins)-1
    others = [key for k,other in enumerate(frame["strings"]) if k != index for key in other if isinstance(key,str)]
    rows,goal,loads = [],[],{}
    for name,(track,motion,mass,radius) in bodies.items():
        # A second cord on the same axle shares the load in unknown proportion.
        if name in others or np.isnan(motion[i]).any():
            continue
        pair = np.zeros((2,count))
        for k,pin in enumerate(pins):
            if path[pin] != name:
                continue
            if k:
                pair[:,k-1] += leaving(xyz,pin,-1,pins[k-1],track[i],radius)
            if k < count:
                pair[:,k] += leaving(xyz,pin,1,pins[k+1],track[i],radius)
        if pair.any():
            weight = -mass*GRAVITY[1]
            need = mass*(motion[i]-GRAVITY)
            loads[name] = pair,need,weight
            rows += list(pair/weight)
            goal += list(need/weight)
    if not loads:
        return Forces(pins,[None]*count)
    heavy = max(weight for _,_,weight in loads.values())
    for k in range(1,count):
        key = path[pins[k]]
        link = np.zeros(count)
        link[[k-1,k]] = 1,-1
        rows.append(link*(BEARING if isinstance(key,str) and key in bodies else FINGER)/heavy)
        goal.append(0.)
    pull = nonnegative(np.array(rows),np.array(goal))
    known = {name:np.linalg.norm(need) < SLACK*weight or
             np.linalg.norm(pair@pull-need) < UNREAD*np.linalg.norm(need)
             for name,(pair,need,weight) in loads.items()}
    visited = {key for key in path if isinstance(key,str) and key in bodies}
    out = []
    for k in range(count):
        # Between two hands nothing but the neighbouring strands can tell.
        ends = visited.intersection(key for j in pins[k:k+2] if isinstance(key := path[j],str)) or visited
        out.append(float(pull[k]) if all(known.get(name) for name in ends) else None)
    return Forces(pins,out)
