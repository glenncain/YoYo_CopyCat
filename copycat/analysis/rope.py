"""Follow the whole string of a 5A clip through time, in the picture plane.

The string keeps its length. Between its supports it hangs, swings and lags
behind like the slack cord it is, and every support it is picked up by or
released from acts on the string as it lay at that moment. The picture then
corrects the strands that show. What an arm hides goes on from what was last
seen, so an arrangement never appears or disappears by itself.

Several explanations of each exposure are carried along until later exposures
settle which one holds.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from itertools import islice
import os
import re
from typing import NamedTuple

import numpy as np

from copycat.analysis.lines import LOOKS, find, learn, length, scenery
from copycat.analysis.sampling import open_video
from copycat.checks.linecheck import path_pins, project_points
from copycat.physics.cord import anchor
from copycat.physics.forces import GRAVITY

NODES = 40
SUBSTEPS,PASSES = 3,24
DRAG = .2           # share of its speed a slack string loses between two exposures
STRETCH = 1.25      # perspective may show the string this much longer than it is
# Costs of one metre of string, unless said otherwise.
SEEN,LOOSE = -.45,-.8       # following a line that looks like string, on and off the expected way
WRONG,LONE = .35,.5         # following one that does not
GAP,HIDDEN = 1.,.35         # string without a line in the open, and next to a hand or the yo-yo
NEAR = .07                  # how far a hand hides the string, metres
REACH = .15                 # distance from the expected strand that costs as much as a line gains
JOINT = .025                # a sharp turn between two lines, metres
PIECES,BEAM,CHAIN,NEXT = 22,20,5,6
# Costs in the comparison of two explanations.
MISSED,UNSEEN,MOVED,LONGER,TURNED,LOST,GONE,SLID,RETIMED,SWITCHED = .5,.45,.35,.5,.02,.5,.8,.4,.03,.02
CLOSE = .03         # string and line this far apart are no longer the same, metres
JUMP = .12          # the surprise of a seen strand counts up to here, metres
WOUND = .08         # string the yo-yo may take up between two exposures, metres
KEEP = 5            # explanations carried along
HOLD = 8            # longest hidden stretch that is filled from both sides, exposures
TIGHT = 1.12        # a strand this much longer than straight hangs loose
BESIDE = .08        # a tight strand may run this far beside the supports of the replay, metres
SHOWN = .3          # least share of a strand that the picture has to show
TURNBACK = .12      # cost of changing between the two directions of time
WITNESSES,AWAY = 24,12      # exposures searched for the same line on the body, and how far off they are
SECTION,OVERLAP = 60,12     # exposures followed at once, and those shared with the next run
AROUND = .55        # the picture is searched this share of the string beyond its supports
SURE,FAR = .016,.1  # a line on a solved strand is string, one this far from all of them is not, metres
# Ways to explain one exposure. s follows lines near the expected strand, l adds a loop of
# otherwise unexplained string, r bends the expected strand onto nearby lines, t pulls it taut first.
# A plan goes on from the one without its last step.
PLANS = ("","r","s","sr","sl","l","ls","t","ts","tsl")


class Support(NamedTuple):
    name: str
    place: np.ndarray


@dataclass
class Strand:
    points: np.ndarray
    length: float
    speed: np.ndarray
    seen: float = 0.
    before: np.ndarray | None = None
    expected: np.ndarray | None = None
    unseen: int = 9         # exposures since it was last seen
    shown: np.ndarray | None = None     # the part of a tight strand that the picture shows


@dataclass
class View:
    """The string-like lines of one exposure and what can hide string there."""
    lines: list
    weight: np.ndarray
    size: np.ndarray
    ways: list
    start: np.ndarray
    stop: np.ndarray
    leave: np.ndarray
    arrive: np.ndarray
    points: np.ndarray
    along: np.ndarray
    owner: np.ndarray
    apart: np.ndarray
    window: np.ndarray


class Guess(NamedTuple):
    cost: float
    parent: int
    supports: list
    strands: list
    own: float          # what the picture alone says against it


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)


def arc(p):
    return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]


def even(p, n=NODES):
    s = arc(p)
    u = np.linspace(0,s[-1],n)
    return np.column_stack([np.interp(u,s,axis) for axis in p.T])


def straight(a, b):
    return a+np.linspace(0,1,NODES)[:,None]*(b-a)


def dense(strands):
    return np.vstack([p[:-1]+t*(p[1:]-p[:-1]) for t in (0,.25,.5,.75) for p in (s.points for s in strands)])


def distance(a, b):
    return np.hypot(a[:,None,0]-b[None,:,0],a[:,None,1]-b[None,:,1])


def supports(frame, ball, scale, cord=0):
    """The supports of one cord in order, named as in the route and placed in the picture."""
    path = frame["strings"][cord]
    pins = path_pins(path)
    xy = project_points(np.array([anchor(frame,path[j]) for j in pins]),frame["balls"][cord],ball,scale)
    return [Support(name,place) for name,place in zip(pins.values(),xy)]


def place(names, own, frame, ball, scale):
    """Put another order of supports into this exposure. None if it needs a place nobody knows."""
    known = {s.name:s.place for s in own}
    out = []
    for name in names:
        if name not in known:
            if not re.fullmatch(r"[LR]\d+",name):
                return None
            known[name] = project_points(np.array([anchor(frame,name)]),frame["balls"][0],ball,scale)[0]
        out.append(Support(name,known[name]))
    return out


def names(held):
    return tuple(s.name for s in held)


def carry(strands, old, new):
    """Hand the string over to a new order of supports, as it lies.

    A released support joins its two strands. A new one divides the strand it
    touches, at the point of the string that is nearest to it.
    """
    a,b = names(old),names(new)
    if a == b:
        return [replace(s) for s in strands]
    n,m = len(a),len(b)
    def alike(i, j):
        # Another finger of the same hand still holds the same part of the string.
        return 1+.1*(a[i] == b[j]) if a[i][0] == b[j][0] else 0
    best = np.zeros((n,m))
    for i in range(n-2,0,-1):
        for j in range(m-2,0,-1):
            best[i,j] = max(best[i+1,j],best[i,j+1],alike(i,j)+best[i+1,j+1] if alike(i,j) else 0)
    pairs,i,j = [(0,0)],1,1
    while i < n-1 and j < m-1:
        if alike(i,j) and best[i,j] == alike(i,j)+best[i+1,j+1]:
            pairs.append((i,j))
            i,j = i+1,j+1
        elif best[i+1,j] >= best[i,j+1]:
            i += 1
        else:
            j += 1
    pairs.append((n-1,m-1))
    out = []
    for (i0,j0),(i1,j1) in zip(pairs,pairs[1:]):
        points,speed = (np.vstack([getattr(s,key) for s in strands[i0:i1]]) for key in ("points","speed"))
        material = sum(s.length for s in strands[i0:i1])
        s = arc(points)
        cuts = [0.]
        for support in new[j0+1:j1]:
            away = np.linalg.norm(points-support.place,axis=1)
            away[s <= cuts[-1]+1] = np.inf
            cuts.append(s[int(away.argmin())])
        cuts.append(s[-1])
        for c,d in zip(cuts,cuts[1:]):
            u = np.linspace(c,max(c+1e-3,d),NODES)
            out.append(Strand(np.column_stack([np.interp(u,s,x) for x in points.T]),
                              (d-c)*material/max(s[-1],1e-6),
                              np.column_stack([np.interp(u,s,x) for x in speed.T])))
    return out


def shorten(p, rest, passes):
    """Links give way but never stretch. Both ends stay put."""
    for _ in range(passes):
        for first in (0,1):
            a,b = p[first:-1:2],p[first+1::2]
            link = b-a
            size = np.linalg.norm(link,axis=1)
            fix = link*(np.maximum(0,size-rest)/np.maximum(size,1e-9)/2)[:,None]
            a += fix
            b -= fix
            if first == 0:
                b[0] -= fix[0]
                a[0] -= fix[0]
            if (len(p)-first)%2 == 0:
                a[-1] += fix[-1]
                b[-1] += fix[-1]
    return p


def material(strands, gaps, total):
    """A strand pulled taut draws string over its supports from the nearest slack."""
    have = np.array([s.length for s in strands])
    spare = max(0.,total-have.sum())
    for j in np.argsort(have-gaps):
        need = gaps[j]-have[j]
        if need > 0:
            taken = min(need,spare)
            spare,need = spare-taken,need-taken
            for k in sorted(range(len(have)),key=lambda k:abs(k-j)):
                if need > 0 and k != j and have[k] > gaps[k]:
                    taken = min(need,have[k]-gaps[k])
                    have[k],need = have[k]-taken,need-taken
            have[j] = gaps[j]
    over = have.sum()-total
    slack = have-gaps
    return have-slack*min(1,over/max(slack.sum(),1e-6)) if over > 0 else have


def advance(strands, old, new, total, gravity):
    """One exposure further, by weight and momentum alone."""
    strands = carry(strands,old,new)
    gaps = np.array([np.linalg.norm(b.place-a.place) for a,b in zip(new,new[1:])])
    for s,a,b,size in zip(strands,new,new[1:],material(strands,gaps,total)):
        first,p,speed = s.points,s.points.copy(),s.speed
        for step in range(1,SUBSTEPS+1):
            x,was = step/SUBSTEPS,p.copy()
            speed = speed*np.exp(-DRAG/SUBSTEPS)
            speed[:,1] += gravity/SUBSTEPS
            p = p+speed/SUBSTEPS
            p[0],p[-1] = first[0]+x*(a.place-first[0]),first[-1]+x*(b.place-first[-1])
            shorten(p,((1-x)*s.length+x*size)/(NODES-1),PASSES)
            speed = (p-was)*SUBSTEPS
        s.before,s.points,s.expected,s.speed,s.length,s.seen,s.unseen = first,p,p,speed,size,0.,s.unseen+1
    return strands,gaps


def view(found, ball, scale, window):
    """Lines worth following. Short ones and unlikely colours count less, and the yo-yo is no string."""
    lines,weight = [],[]
    for line in found:
        w = np.clip((line.string-.25)/.6,0,1)*np.clip((length(line.points)/scale-.03)/.05,.15,1)
        if w > .12 and np.linalg.norm(line.points-ball,axis=1).mean() > .045*scale:
            lines.append(line.points)
            weight.append(w)
    size = np.array([length(p) for p in lines])
    ways = [q for p in lines for q in (p,p[::-1])]
    parts = [even(p,max(3,int(s/(.015*scale)))) for p,s in zip(lines,size)]
    def ends(key):
        return np.array([key(p) for p in ways]).reshape(-1,2)
    return View(
        lines,np.array(weight),size,ways,ends(lambda p:p[0]),ends(lambda p:p[-1]),
        unit(ends(lambda p:p[min(4,len(p)-1)]-p[0])),unit(ends(lambda p:p[-1]-p[-1-min(4,len(p)-1)])),
        np.vstack(parts) if parts else np.zeros((0,2)),
        unit(np.vstack([np.gradient(p,axis=0) for p in parts])) if parts else np.zeros((0,2)),
        np.repeat(np.arange(len(parts)),[len(p) for p in parts]),
        _apart(parts),window)


def _apart(parts):
    """How far each line strays from each other one."""
    if not parts:
        return np.zeros((0,0))
    first = np.cumsum([0,*(len(p) for p in parts[:-1])])
    points = np.vstack(parts)
    return np.maximum.reduceat(np.minimum.reduceat(distance(points,points),first,axis=1),first,axis=0)


def _strays(seen, points):
    """Mean distance of each line from a strand."""
    return np.bincount(seen.owner,distance(seen.points,points).min(1))/np.bincount(seen.owner)


def _gap(p, q, out, back, hubs, window, scale):
    """Price and size of a straight stretch without a line between two lines."""
    step = q-p
    size = np.linalg.norm(step,axis=-1)
    along = unit(step)
    middle = (p+q)/2
    hidden = np.linalg.norm(middle[...,None,:]-hubs,axis=-1).min(-1) < NEAR*scale
    hidden |= ((middle < window[0]+4)|(middle > window[1]-4)).any(-1)
    price = size*np.where(hidden,HIDDEN,GAP)
    bend = JOINT*scale
    for way in (out,back):
        if way is not None:
            price = price+bend*np.minimum(1-(along*way).sum(-1),1.2)*np.minimum(size/(.05*scale),1)
    if out is not None and back is not None:
        price = price+bend/2*np.minimum(1-(out*back).sum(-1),1.5)
    return price,size


def chain(seen, free, a, b, strand, hubs, most, scale, loose):
    """The cheapest sequence of lines from one support to the next, and what it saves over a straight gap."""
    gap = float(np.linalg.norm(b-a))
    want,pace = (most,.02) if loose else (strand.length,.12)
    price = _gap(a[None],b[None],None,None,hubs,seen.window,scale)[0][0]
    best = price+pace*abs(gap-want),[],gap
    pool = np.flatnonzero(free)
    if not len(pool):
        return best,0.
    w,size = seen.weight[pool],seen.size[pool]
    if loose:
        cost = size*(LOOSE*w+LONE*(1-w))+.0125*scale
    else:
        away = _strays(seen,strand.points)[pool]/(REACH*scale)
        near = np.array([np.linalg.norm(strand.points-seen.lines[j][len(seen.lines[j])//2],axis=1).argmin() for j in pool])
        way = unit(strand.points[np.minimum(near+2,NODES-1)]-strand.points[np.maximum(near-2,0)])
        skew = 1-abs((way*unit(seen.stop[2*pool]-seen.start[2*pool])).sum(1))
        cost = size*(SEEN*w+WRONG*(1-w)+.45*np.minimum(away,2.5)**1.2+.15*skew)+.008*scale
    keep = np.argsort(cost)[:PIECES]
    ids = (2*pool[keep][:,None]+[0,1]).ravel()
    cost,size = np.repeat(cost[keep],2),np.repeat(size[keep],2)
    start,stop,leave,arrive = (getattr(seen,key)[ids] for key in ("start","stop","leave","arrive"))
    first,d0 = _gap(a[None],start,None,leave,hubs,seen.window,scale)
    last,d1 = _gap(stop,b[None],arrive,None,hubs,seen.window,scale)
    link,d2 = _gap(stop[:,None],start[None],arrive[:,None],leave[None],hubs,seen.window,scale)
    follow = np.argsort(link+cost,axis=1)[:,:NEXT]
    beam = [(first[j]+cost[j],d0[j]+size[j],(j,)) for j in range(len(ids))]
    for _ in range(CHAIN):
        beam = sorted(x for x in beam if x[1] <= most)[:BEAM]
        for price,run,way in beam:
            j = way[-1]
            total = price+last[j]+pace*abs(run+d1[j]-want)
            if run+d1[j] <= most and total < best[0]:
                best = total,[ids[k] for k in way],run+d1[j]
        beam = [(price+link[way[-1],k]+cost[k],run+d2[way[-1],k]+size[k],way+(k,))
                for price,run,way in beam for k in follow[way[-1]]
                if all(ids[k]//2 != ids[q]//2 for q in way) and d2[way[-1],k] < .3*scale]
    return best,_gap(a[None],b[None],None,None,hubs,seen.window,scale)[0][0]+pace*abs(gap-want)-best[0]


def _adopt(strand, points, size, seen):
    """A strand that shows takes its shape and its speed from the picture."""
    moved = points-even(strand.before)
    known = 0. if strand.unseen == 1 else .5
    strand.speed = known*strand.speed+(1-known)*moved
    strand.points,strand.length,strand.seen,strand.unseen = points,size,seen,0


def explain(strands, free, step, held, gaps, seen, hubs, total, scale):
    """Apply one step of a plan. `free` marks the lines that no strand follows yet."""
    strands,free = [replace(s) for s in strands],free.copy()
    ends = [(a.place,b.place) for a,b in zip(held,held[1:])]

    def room(j):
        return STRETCH*total-sum(s.length if s.seen else gaps[k] for k,s in enumerate(strands) if k != j)

    def use(j, ids, size, before=None, after=None):
        before = ends[j][0][None] if before is None else before
        after = ends[j][1][None] if after is None else after
        points = even(np.vstack([before,*(seen.ways[k] for k in ids),after]),91)
        for _ in range(4):
            points[1:-1] = .25*points[:-2]+.5*points[1:-1]+.25*points[2:]
        for k in ids:
            # The same string may show twice in one exposure.
            free[seen.apart[:,k//2] < CLOSE*scale] = False
            free[k//2] = False
        _adopt(strands[j],even(points),max(size,gaps[j]),seen.size[np.array(ids)//2].sum()/size)

    def follow():
        for j in np.argsort(-gaps):
            s = strands[j]
            if not s.seen:
                (_,ids,size),_ = chain(seen,free,*ends[j],s,hubs,min(room(j),1.3*s.length+.3*scale),scale,False)
                shown = seen.size[np.array(ids,int)//2].sum()
                if ids and shown >= max(.3*size,.04*scale):
                    use(j,ids,size)

    def loop():
        """A loop held in a hand or thrown off the yo-yo: visible string that no strand explains."""
        best = .04*scale,None
        for j,s in enumerate(strands):
            most = room(j)-(s.length if s.seen else 0)
            # A strand that shows may still end in a loop that comes back to its support.
            for a,b in ((ends[j][0],)*2,(ends[j][1],)*2) if s.seen else (ends[j],):
                gap = float(np.linalg.norm(b-a))
                if most < gap+.15*scale:
                    continue
                (_,ids,size),gain = chain(seen,free,a,b,s,hubs,most,scale,True)
                ids = np.array(ids,int)
                shown = (seen.size[ids//2]*seen.weight[ids//2]).sum()
                if shown > max(.15*scale,.4*(size-gap)) and gain > best[0]:
                    best = gain,(j,a,b,ids,size)
        if best[1]:
            j,a,b,ids,size = best[1]
            s = strands[j]
            if s.seen:
                before,after = (s.points,None) if a is ends[j][1] else (None,s.points)
                size += s.length
            use(j,ids,size,*((before,after) if s.seen else (None,None)))

    def bend():
        if not len(seen.points):
            return
        for j,s in enumerate(strands):
            if s.seen or length(s.points) < .1*scale:
                continue
            p = s.points.copy()
            most = max(s.length,STRETCH*total-sum(o.length for o in strands if o is not s))
            for reach in (.12,.09,.06,.045):
                away = distance(p,seen.points)/scale
                away += .12*(1-abs(unit(np.gradient(p,axis=0))@seen.along.T))
                away += .06*(1-seen.weight[seen.owner])+10*~free[seen.owner]
                near = away.argmin(1)
                hit = away[np.arange(NODES),near] < reach
                move,share = np.where(hit[:,None],seen.points[near]-p,0.),hit.astype(float)
                for _ in range(3):
                    move[1:-1] = .25*move[:-2]+.5*move[1:-1]+.25*move[2:]
                    share[1:-1] = .25*share[:-2]+.5*share[1:-1]+.25*share[2:]
                p[1:-1] += .8*(move/np.maximum(share,.35)[:,None])[1:-1]
                for _ in range(2):
                    p[1:-1] = .15*p[:-2]+.7*p[1:-1]+.15*p[2:]
                p = shorten(p,min(most,max(s.length,length(p)))/(NODES-1),30)
            if hit.mean() > .35:
                _adopt(s,p,max(length(p),gaps[j]),float(hit.mean()))

    def taut():
        for s,(a,b),gap in zip(strands,ends,gaps):
            s.points,s.length = straight(a,b),gap
            s.speed = s.points-even(s.before)

    dict(s=follow,l=loop,r=bend,t=taut)[step]()
    return strands,free


def judge(strands, gaps, seen, hubs, total, scale):
    """String that shows but is not explained, string that should show but does not, and sudden moves."""
    missed = unseen = moved = turned = 0.
    if len(seen.points):
        away = distance(seen.points,dense(strands)).min(1)
        known = 1-np.minimum(away/(CLOSE*scale),1)**1.5
        known = np.bincount(seen.owner,known)/np.bincount(seen.owner)
        missed = (seen.weight*seen.size*(1-known)).sum()
    for s in strands:
        link = np.diff(s.points,axis=0)
        size = np.linalg.norm(link,axis=1)
        middle = (s.points[1:]+s.points[:-1])/2
        open_ = distance(middle,hubs).min(1) > NEAR*scale
        open_ &= ((middle > seen.window[0]+4)&(middle < seen.window[1]-4)).all(1)
        away = distance(middle,seen.points).min(1) if len(seen.points) else np.full(len(middle),np.inf)
        unseen += (size*open_*np.minimum(away/(CLOSE*scale),1)**1.5).sum()
        jump = np.linalg.norm(s.points-s.expected,axis=1).mean()
        moved += (min(jump,JUMP*scale) if s.seen else jump)*min(1,size.sum()/(.3*scale))
        if size.sum() > .05*scale:
            way = unit(np.diff(even(s.points,20),axis=0))
            turn = np.arctan2(way[:-1,0]*way[1:,1]-way[:-1,1]*way[1:,0],(way[1:]*way[:-1]).sum(1))
            # A loop turns one way all along. A string that turns to and fro is rarely real.
            turned += abs(turn).sum()-.75*abs(turn.sum())
    longer = max(0,sum(s.length for s in strands)-1.05*total)
    picture = (MISSED*missed+UNSEEN*unseen)/scale
    return picture+(MOVED*moved+LONGER*longer)/scale+TURNED*turned,picture


def _sudden(old, new, scale):
    """Slack is given and taken by supports that near or part. More than that cannot come or go at once.

    Nor does it run past a support from one strand to the next within one exposure.
    """
    had,have = (np.array([(s.length,np.linalg.norm(s.points[-1]-s.points[0])) for s in strands]) for strands in (old,new))
    def excess(before, after):
        slack,parted = (after[...,0]-after[...,1])-(before[...,0]-before[...,1]),after[...,1]-before[...,1]
        return np.maximum(0,np.maximum(-slack-np.maximum(0,parted),slack-np.maximum(0,-parted))/scale-WOUND)
    cost = GONE*float(excess(had.sum(0),have.sum(0)))
    if len(had) == len(have):
        cost += SLID*float(excess(had,have).sum())/2
    return cost


def follow(frames, balls, found, windows, total, scale, fps, *, timing=2, back=False):
    """The cheapest story of the string over a run of exposures. `found` is empty where nothing shows.

    The replay gives the order of supports. A change of supports may happen up
    to `timing` exposures earlier or later than it says.
    """
    gravity = -GRAVITY[1]*scale/fps**2
    own = [supports(frame,ball,scale) for frame,ball in zip(frames,balls)]
    order = range(len(frames))[::-1] if back else range(len(frames))
    guesses = history = None
    for i in order:
        seen = view(found[i],balls[i],scale,windows[i])
        orders = {names(own[i]):0.}
        for j in range(max(0,i-timing),min(len(frames),i+timing+1)):
            orders.setdefault(names(own[j]),RETIMED*abs(i-j))
        held = [(at,cost) for key,cost in orders.items()
                if (at := place(key,own[i],frames[i],balls[i],scale)) is not None]
        if guesses is None:
            history = []
            start = [Strand(straight(a.place,b.place),float(np.linalg.norm(b.place-a.place)),np.zeros((NODES,2)))
                     for a,b in zip(own[i],own[i][1:])]
            guesses = [Guess(0.,0,own[i],start,0.)]
        new = []
        for parent,guess in enumerate(guesses):
            had = sum(s.length for s in guess.strands)
            for at,cost in held:
                hubs = np.array([s.place for s in at[1:]]+[balls[i]])
                strands,gaps = advance(guess.strands,guess.supports,at,total,gravity)
                cost += SWITCHED*(names(at) != names(guess.supports))
                known = {"":(strands,np.ones(len(seen.lines),bool))}
                for plan in PLANS if seen.lines else ("",):
                    if plan:
                        known[plan] = explain(*known[plan[:-1]],plan[-1],at,gaps,seen,hubs,total,scale)
                    trial,_ = known[plan]
                    price,picture = judge(trial,gaps,seen,hubs,total,scale)
                    lost = LOST*max(0,(had-sum(s.length for s in trial))/scale-WOUND)
                    lost += _sudden(guess.strands,trial,scale)
                    new.append(Guess(guess.cost+cost+price+lost,parent,at,trial,
                                     picture+lost+SWITCHED*(names(at) != names(own[i]))))
        new.sort(key=lambda g:g.cost)
        kept = []
        for g in new:
            if all(names(g.supports) != names(k.supports) or max(
                    np.linalg.norm(a.points-b.points,axis=1).max() for a,b in zip(g.strands,k.strands)) > CLOSE*scale
                   for k in kept):
                kept.append(g)
            if len(kept) == KEEP:
                break
        guesses = [g._replace(cost=g.cost-kept[0].cost) for g in kept]
        history.append(kept)
    story,j = [],0
    for kept in reversed(history):
        story.append(kept[j])
        j = kept[j].parent
    return story if back else story[::-1]


def settle(*args, **options):
    """Follow the string in both directions of time and keep the better explanation of each stretch."""
    ways = follow(*args,**options),follow(*args,back=True,**options)
    scale = args[5]
    total,came = np.array([way[0].own for way in ways]),[]
    for i in range(1,len(ways[0])):
        turn = [TURNBACK+_sudden(ways[1-j][i-1].strands,ways[j][i].strands,scale) for j in (0,1)]
        both = np.stack([total,total[::-1]+turn])
        came.append(both.argmin(0))
        total = both.min(0)+[way[i].own for way in ways]
    j = int(total.argmin())
    pick = [j]
    for step in reversed(came):
        j = 1-j if step[j] else j
        pick.append(j)
    balls,found,windows = args[1:4]
    story = []
    for i,j in enumerate(reversed(pick)):
        seen = view(found[i],balls[i],scale,windows[i])
        guess = ways[j][i]
        story.append(guess._replace(strands=measure(guess.strands,seen,scale)) if seen.lines else guess)
    return bridge(story)


def measure(strands, seen, scale):
    """Read where tight strands run from the lines along them, however near the supports are."""
    strands,taken = [replace(s) for s in strands],np.zeros(len(seen.lines),bool)
    fits = []
    for j,s in enumerate(strands):
        a,b = s.points[0],s.points[-1]
        gap = float(np.linalg.norm(b-a))
        if gap < .08*scale or s.seen and s.length > TIGHT*gap:
            # Its own lines are no evidence for a neighbour.
            if s.seen:
                taken |= _strays(seen,s.points) < SURE*scale
            continue
        way = (b-a)/gap
        across = np.array([-way[1],way[0]])
        x,y = (seen.points-a)@way/gap,(seen.points-a)@across/scale
        good = (abs(seen.along@way) > .94)&(x > -.05)&(x < 1.05)&(seen.weight[seen.owner] > .35)
        for n in np.unique(seen.owner[good&(abs(y) < BESIDE)]):
            own = good&(seen.owner == n)
            if own.sum() < 3 or np.ptp(x[own]) < .1:
                continue
            slope,rise = np.polyfit(x[own],y[own],1)
            # A short line says little about its direction. The supports help out.
            trust = min(1,np.ptp(x[own])/.4)
            slope *= trust
            rise = y[own].mean()-slope*x[own].mean()
            ends = max(abs(rise),abs(rise+slope))
            if ends > BESIDE:
                continue
            near = good&(abs(y-rise-slope*x) < .008)
            cover = len(np.unique((20*x[near]).astype(int)))/21
            fits.append((cover-.5*ends/BESIDE,j,near,cover,(a,way,across,gap)))
    done = set()
    for _,j,near,cover,(a,way,across,gap) in sorted(fits,key=lambda f:-f[0]):
        near = near&~taken[seen.owner]
        if j in done or near.sum() < 3 or cover < max(SHOWN,.8*strands[j].seen):
            continue
        x,y = (seen.points[near]-a)@way/gap,(seen.points[near]-a)@across
        if np.ptp(x) < SHOWN:
            continue
        u = np.linspace(x.min(),x.max(),12)
        curve = a+u[:,None]*gap*way+np.polyval(np.polyfit(x,y,2 if np.ptp(x) > .5 else 1),u)[:,None]*across
        s = strands[j]
        s.shown,s.seen = curve,float(cover)
        s.points = even(np.vstack([s.points[:1],curve[(u > .03)&(u < .97)],s.points[-1:]]))
        taken[np.unique(seen.owner[near])] = True
        done.add(j)
    return strands


def _onto(points, a, b):
    """A strand carried to new places of its supports."""
    u = (arc(points)/max(arc(points)[-1],1e-6))[:,None]
    return points+(1-u)*(a-points[0])+u*(b-points[-1])


def bridge(story):
    """Fill in what is hidden for a moment.

    It passes from the way it lay before to the way it shows up again. A strand
    that is tight on either side of the gap stays tight, since nothing let it go.
    """
    def nearest(i, j, step):
        held = names(story[i].supports)
        for k in range(i+step,i+step*(HOLD+1),step):
            if not 0 <= k < len(story) or names(story[k].supports) != held:
                return None
            if story[k].strands[j].seen:
                return k
        return None

    out = []
    for i,guess in enumerate(story):
        strands = list(guess.strands)
        for j,s in enumerate(strands):
            if s.seen:
                continue
            a,b = (guess.supports[n].place for n in (j,j+1))
            gap = float(np.linalg.norm(b-a))
            sides = [(abs(k-i),story[k].strands[j]) for k in (nearest(i,j,-1),nearest(i,j,1)) if k is not None]
            loose = [length(x.points) > TIGHT*np.linalg.norm(x.points[-1]-x.points[0]) for _,x in sides]
            if not any(loose):
                strands[j] = replace(s,points=straight(a,b),length=gap)
            elif len(sides) == 2:
                (m,before),(n,after) = sides
                x = m/(m+n)
                size = (1-x)*before.length+x*after.length
                most = max(sum(y.length for y in story[k].strands) for k in (i-m,i+n))
                if size+sum(y.length for y in strands if y is not s) < 1.1*most:
                    strands[j] = replace(s,points=(1-x)*_onto(before.points,a,b)+x*_onto(after.points,a,b),length=size)
        out.append(guess._replace(strands=strands))
    return out


def _window(held, ball, total, shape):
    places = np.array([s.place for s in held]+[ball])
    low = np.clip(places.min(0)-AROUND*total,0,None).astype(int)
    high = np.minimum(places.max(0)+AROUND*total,shape[1::-1]).astype(int)
    return np.array([low,high])


def samples(found, strands, ball, scale):
    """Lines along strands that are known to be right, and short lines far from all of them."""
    points = np.vstack([even(p,80) for p in strands])
    along = unit(np.vstack([np.gradient(even(p,80),axis=0) for p in strands]))
    string,other = [],[]
    for line in found:
        p = line.points
        if np.linalg.norm(p-ball,axis=1).mean() < .045*scale:
            continue
        away = distance(p,points)
        off,size = np.percentile(away.min(1),80),length(p)
        way = unit(p[-1]-p[0])
        if off < SURE*scale and abs(along[away[len(p)//2].argmin()]@way) > .95 and size > .05*scale:
            string.append(line)
        # A long line far away may well be a loop that the replay misses.
        elif off > FAR*scale and size < .12*scale:
            other.append(line)
    return string,other


def _torso(frame, ball, scale):
    """Centre of the trunk in the picture, and the turn that sets it upright."""
    trunk = project_points(np.array(frame["body"],float)[[5,6,11,12]],frame["balls"][0],ball,scale)
    up = unit(trunk[:2].mean(0)-trunk[2:].mean(0))
    return trunk.mean(0),np.array([[-up[1],up[0]],[-up[0],-up[1]]])


def worn(found, frames, balls, scale):
    """Take prints, seams and folds for string less readily.

    They return to the same place on the body, with the same direction and
    colour, in exposures far apart. String hardly ever does.
    """
    marks = []
    for lines,frame,ball in zip(found,frames,balls):
        centre,turn = _torso(frame,ball,scale)
        ids = [n for n,line in enumerate(lines) if line.string > .2]
        parts = [(even(lines[n].points,max(3,int(length(lines[n].points)/(.015*scale))))-centre)@turn.T/scale for n in ids]
        marks.append((ids,np.vstack(parts),unit(np.vstack([np.gradient(p,axis=0) for p in parts])),
                      np.repeat(np.arange(len(ids)),[len(p) for p in parts]),
                      np.repeat([lines[n].colour[:3] for n in ids],[len(p) for p in parts],axis=0)) if ids else None)
    out = []
    for i,(lines,mine) in enumerate(zip(found,marks)):
        others = [j for j in np.linspace(0,len(found)-1,WITNESSES).astype(int) if abs(j-i) >= AWAY and marks[j]]
        if not mine or len(others) < 4:
            out.append(lines)
            continue
        ids,points,along,owner,colour = mine
        again = np.zeros(len(ids))
        for _,at,way,_,tint in (marks[j] for j in others):
            n,m = np.nonzero(distance(points,at) < .015)
            same = (abs((along[n]*way[m]).sum(1)) > .9)&(np.linalg.norm(colour[n]-tint[m],axis=1) < 2)
            hit = np.bincount(n[same],minlength=len(points)) > 0
            again += np.bincount(owner,hit)/np.bincount(owner) > .5
        share = dict(zip(ids,np.clip((again/len(others)-.08)/.2,0,1)))
        out.append([line._replace(string=line.string*(1-.85*share.get(n,0.))) for n,line in enumerate(lines)])
    return out


def _teach(found, strands, balls, scale):
    string,other = [],[]
    for lines,known,ball in zip(found,strands,balls):
        a,b = samples(lines,known,ball,scale)
        string += a
        other += b
    if len(string) < 20 or len(other) < 20:
        raise ValueError("区间内看清的绳太少，学不到绳的颜色，请换更长或更清楚的区间")
    judge_line = learn(string,other)
    return [[judge_line(line) for line in lines] for lines in found]


def _sections(count):
    for first in range(0,count,SECTION):
        yield first,min(count,first+SECTION),max(0,first-OVERLAP),min(count,first+SECTION+OVERLAP)


def _follow_all(way, frames, balls, found, windows, total, scale, fps):
    jobs = list(_sections(len(frames)))
    def cut(job):
        part = slice(job[2],job[3])
        return [x[part] for x in (frames,balls,found,windows)]+[total,scale,fps]
    try:
        with ProcessPoolExecutor(min(4,os.cpu_count() or 1,len(jobs))) as pool:
            parts = [pool.submit(way,*cut(job)) for job in jobs]
            parts = [part.result() for part in parts]
    except (BrokenProcessPool,OSError):
        # Some machines do not allow helper processes.
        parts = [way(*cut(job)) for job in jobs]
    return [guess for (first,last,lo,_),part in zip(jobs,parts) for guess in part[first-lo:last-lo]]


def _solved(frame, ball, scale):
    return [project_points(np.array([anchor(frame,key) for key in frame["strings"][0]]),frame["balls"][0],ball,scale)]


def string_lines(file, frames, spec, lo, hi):
    """All lines found in exposures lo to hi, and the same lines judged by how much each looks like string."""
    scale,rope = spec["pixelsPerMeter"],spec.ropes[0]
    frames,balls = frames[lo:hi+1],[np.asarray(p[:2],float) for p in rope["ball"][lo:hi+1]]
    with open_video(file) as (plan,images):
        empty = scenery(list(islice(images,0,None,max(1,plan.count//LOOKS))))
    windows = [_window(supports(frame,ball,scale),ball,rope["cordLength"]*scale,empty.shape) for frame,ball in zip(frames,balls)]
    with open_video(file) as (plan,images), ThreadPoolExecutor(4) as pool:
        images,found = zip(windows,islice(images,lo,hi+1)),[]
        while batch := list(islice(images,8)):
            found += pool.map(lambda item:find(item[1],empty,*item[0]),batch)
    known = [_solved(frame,ball,scale) for frame,ball in zip(frames,balls)]
    return found,worn(_teach(found,known,balls,scale),frames,balls,scale),windows


def follow_video(file, frames, spec, lo, hi):
    """The string of a clip with a solved replay, for exposures lo to hi."""
    scale,rope = spec["pixelsPerMeter"],spec.ropes[0]
    found,lines,windows = string_lines(file,frames,spec,lo,hi)
    frames,balls = frames[lo:hi+1],[np.asarray(p[:2],float) for p in rope["ball"][lo:hi+1]]
    # The first story shows loops the replay lacks, which are string as well.
    for way in (follow,settle):
        story = _follow_all(way,frames,balls,lines,windows,rope["cordLength"]*scale,scale,spec["fps"])
        if way is follow:
            known = [[s.points for s in guess.strands] for guess in story]
            lines = worn(_teach(found,known,balls,scale),frames,balls,scale)
    return dict(zip(range(lo,hi+1),story))
