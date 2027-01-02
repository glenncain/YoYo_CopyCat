"""Find string that runs round a whole hand instead of one finger.

A finger that holds the string bends it at one point. Where two straight strands
reach a hand several centimetres apart, the string crosses the hand between them:
over the palm if it shows there, and behind the hand if it does not. Pinned to a
finger in front instead, the string that belongs across the hand is left over and
dangles there as a loop.
"""
import json
from typing import NamedTuple

import cv2
import numpy as np

from copycat.analysis.analyze import calibrated_tracks
from copycat.analysis.calibration import lookup
from copycat.analysis.calibration_spec import FINGERS
from copycat.analysis.project import packed, resolve, sources
from copycat.analysis.refine import (HANDS, SPARE, Visit, _one, _place, _reachable, _single, _steps, connect, expand,
                                     read_lines, rename, write)
from copycat.checks.linecheck import project_points
from copycat.motion import reference

EDGE = (2,3,5,6,9,13,17,18)     # joints at the rim of the hand
REACH,MISS = .08,.06            # a strand ends this close to the hand and points this close to its next support, metres
STRAIGHT = .97                  # chord of a straight stroke as a share of its length
LONG,FULL = .06,.15             # shortest stroke that counts, and length that counts in full, metres
ON = .05                        # a strand may run on unseen this far, metres
APART,BETTER = .04,.03          # the joints are this far apart, and fit better than one finger by this much, metres
OFF = .08                       # distance between the strands and the joints that costs as much as one strand gains, metres
SHOWN,RIM = .3,.005             # string shows over this share of the way if it crosses in front, and inside the hand, metres
HIDES = 30                      # other strands can show there too, so the exposures with the least string tell, percent
NEED,ABSENT = .7,-.35           # worth of an ordinary exposure, and of one that does not show both strands
SEEN = .3                       # a strand worth less is not drawn
GAIN = 2.5                      # worth of a stretch that is believed
BEFORE = 15                     # the string got there when the hand took it, if that was this few exposures away


class Stroke(NamedTuple):
    start: np.ndarray
    stop: np.ndarray
    weight: float


class End(NamedTuple):
    """Where a strand meets the hand, which way it runs on, and how well it shows."""
    place: np.ndarray
    way: np.ndarray
    worth: float
    stroke: int


class Wrap(NamedTuple):
    first: int
    last: int
    visit: str
    enter: int
    leave: int
    side: str           # of the hand, as the camera sees it
    strands: dict       # exposure to the straight strands on both sides, where they show
    gain: float


def strokes(lines, scale):
    """The straight lines of one exposure."""
    out = []
    for k in np.unique(lines.owner):
        points,weight = lines.points[lines.owner == k],lines.weight[lines.owner == k]
        chord = np.linalg.norm(points[-1]-points[0])
        if chord > LONG*scale and chord > STRAIGHT*np.linalg.norm(np.diff(points,axis=0),axis=1).sum():
            out.append(Stroke(points[0],points[-1],weight.mean()))
    return out


def ends(found, hand, goal, scale):
    """Strokes that run from the hand towards the next support."""
    out = []
    for k,stroke in enumerate(found):
        for near,far in ((stroke.start,stroke.stop),(stroke.stop,stroke.start)):
            size = np.linalg.norm(far-near)
            way,to = (far-near)/size,goal-near
            miss = abs(to@[-way[1],way[0]])/scale
            if to@way > 0 and miss < MISS and np.linalg.norm(hand-near,axis=1).min() < REACH*scale:
                out.append(End(near,-way,stroke.weight*min(1,size/scale/FULL)-5*miss,k))
    return out


def off(end, joints, scale):
    """How far joints lie from a strand that may run on a little, in metres."""
    d = (joints-end.place)/scale
    along = d@end.way
    return np.hypot(d@[-end.way[1],end.way[0]],np.where(along > 0,np.maximum(0,along-ON),along))


def visits(row):
    """Runs of neighbouring contacts on one hand, as the positions of their first and last one."""
    names = [reference(v.node) for v in row]
    out,j = [],1
    while j < len(names)-1:
        k = j
        if names[j] in FINGERS:
            while k+1 < len(names)-1 and names[k+1] in FINGERS and names[k+1][0] == names[j][0]:
                k += 1
            out.append((j,k))
        j = k+1
    return out


def _worth(lines, hand, before, after, scale):
    """Worth of every pair of joints in one exposure."""
    worth = np.full((len(EDGE),len(EDGE)),ABSENT)
    found,joints = strokes(lines,scale),hand[list(EDGE)]
    apart = np.linalg.norm(joints[:,None]-joints[None],axis=2) > APART*scale
    for a in ends(found,hand,before,scale):
        for b in ends(found,hand,after,scale):
            if a.stroke == b.stroke:
                continue
            miss = off(a,joints,scale)[:,None]+off(b,joints,scale)
            one = (off(a,hand[1:],scale)+off(b,hand[1:],scale)).min()
            each = a.worth+b.worth-miss/OFF-NEED
            worth = np.where(apart&(one-miss > BETTER),np.maximum(worth,each),worth)
    return worth


def strands(lines, hand, joints, goals, scale):
    """The straight strands to both joints that one exposure shows, each from its other support or None."""
    found = strokes(lines,scale)
    known = [[(end.worth-off(end,hand[joint][None],scale)[0]/OFF,end) for end in ends(found,hand,goal,scale)]
             for joint,goal in zip(joints,goals)]
    options = [[row for row in rows if row[0] > SEEN]+[(0.,None)] for rows in known]
    _,a,b = max(((x+y,a,b) for x,a in options[0] for y,b in options[1]
                 if a is None or b is None or a.stroke != b.stroke),key=lambda row:row[0])
    out = []
    for end,joint,goal in zip((a,b),joints,goals):
        if end is None:
            out.append(None)
            continue
        # The line stays where the picture shows it and turns to its support only there.
        near = end.place+end.way*np.clip((hand[joint]-end.place)@end.way,0,ON*scale)
        out.append(np.array([goal,end.place+end.way*((goal-end.place)@end.way),near]))
    return out


def crossing(lines, hand, joints, scale):
    """Share of the way from one joint to the other on which string shows on the hand."""
    outline = cv2.convexHull(hand.astype(np.float32))
    inside = np.array([cv2.pointPolygonTest(outline,(float(x),float(y)),True) for x,y in lines.points]) > RIM*scale
    first,last = hand[list(joints)]
    size = np.linalg.norm(last-first)
    way = (last-first)/max(size,1e-6)
    share = (lines.points-first)@way/max(size,1e-6)
    on = inside&(share > 0)&(share < 1)&(abs(lines.along@way) > .5)
    bins = np.zeros(8)
    np.maximum.at(bins,(share[on]*len(bins)).astype(int),lines.weight[on])
    # Next to the joints the strands themselves reach onto the hand.
    return bins[1:-1].mean()


def _best(worth):
    """The stretch and pair of joints with the largest sum."""
    best = 0,0,0,0,0
    for j,a in enumerate(EDGE):
        for k,b in enumerate(EDGE):
            if (a-1)//4 == (b-1)//4:
                continue
            total = start = 0
            for i,x in enumerate(worth[:,j,k]):
                if total <= 0:
                    total,start = 0,i
                total += x
                if total > best[0]:
                    best = total,start,i,j,k
    return best


def wraps(rows, frames, points, balls, lines, scale):
    """Every stretch in which the picture shows the string going round a hand."""
    runs,known = {},{}
    for i,(row,frame,found) in enumerate(zip(rows,frames,lines)):
        if not found:
            continue
        seen = project_points(np.array([_place(frame,v.node) for v in row]),frame["balls"][0],balls[i],scale)
        for a,b in visits(row):
            first = HANDS[reference(row[a].node)[0]]
            view = found,points[i][first:first+21],seen[a-1],seen[b+1]
            runs.setdefault(row[a].id,{})[i],known[row[a].id,i] = _worth(*view,scale),view
    out = []
    for name,run in runs.items():
        todo = [(min(run),max(run))]
        while todo:
            lo,hi = todo.pop()
            worth = np.array([run[i] if i in run else np.full((len(EDGE),)*2,ABSENT) for i in range(lo,hi+1)])
            gain,first,last,j,k = _best(worth) if hi >= lo else (0,)*5
            if gain < GAIN:
                continue
            first,last = lo+first,lo+last
            todo += [(lo,first-1),(last+1,hi)]
            # Taut string cannot slip behind a hand unnoticed, so it has been there since the hand took it.
            first,last = lo if first-lo <= BEFORE else first,hi if hi-last <= BEFORE else last
            shown,over,joints = {},[],(EDGE[j],EDGE[k])
            for i in range(first,last+1):
                if i in run:
                    found,hand,before,after = known[name,i]
                    shown[i] = strands(found,hand,joints,(before,after),scale)
                    over.append(crossing(found,hand,joints,scale))
            side = "front" if np.percentile(over,HIDES) > SHOWN else "back"
            out.append(Wrap(first,last,name,*joints,side,shown,float(gain)))
    return sorted(out,key=lambda wrap:wrap[:3])


def _support(hand, joint, side, row):
    """A contact on one side of the hand. Another strand on the same spot lies under it."""
    name = f"{hand}{joint}"
    layer = sum(isinstance(v.node,dict) and v.node["joint"] == name and v.node["side"] == side
                and v.node["along"] == 0 for v in row)
    return dict(type="support",joint=name,along=0.,side=side,layer=layer,
                evidence="两段直线在手的两侧到达，中间"+("看得到线，绳从手前横过" if side == "front" else "看不到线，绳从手后绕过"))


def turn(row, wrap):
    """The contacts of one exposure with the string across the hand."""
    a,b = next((a,b) for a,b in visits(row) if row[a].id == wrap.visit)
    hand,rest = reference(row[a].node)[0],[*row[:a],*row[b+1:]]
    return [*row[:a],Visit(f"{wrap.visit}_b{wrap.enter}",_support(hand,wrap.enter,wrap.side,rest),row[a].before),
            Visit(f"{wrap.visit}_b{wrap.leave}",_support(hand,wrap.leave,wrap.side,rest)),*row[b+1:]]


def _let_go(rows, wrap, frames, most):
    """Spread the release over the last exposures of a wrap, while the strands beyond it still have their room."""
    last = wrap.last
    if last+1 == len(rows) or _one(rows[last],rows[last+1]):
        return
    between = _steps(rows[last],rows[last+1],frames[last],most)
    first = last-len(between)+1
    if first > wrap.first and all(row == rows[last] for row in rows[first-1:last]):
        rows[first:last+1] = between


def _touches(wrap, frames):
    return any(wrap.first-1 <= i <= wrap.last+1 for i in frames)


def _draw(files, case, rows, found):
    """Trace the straight strands that the picture shows at every wrap."""
    table,given,rules = (json.loads(files[k]) for k in ("observations","hypotheses","constraints"))
    for wrap in found:
        names = [f"{wrap.visit}_b{joint}" for joint in (wrap.enter,wrap.leave)]
        for i,shown in wrap.strands.items():
            ids,row = [v.id for v in rows[i]],table["observations"][i]
            if any(name not in ids for name in names):
                continue
            a,b = (ids.index(name) for name in names)
            for key,pair,line in zip((f"{wrap.visit}-in",f"{wrap.visit}-out"),((a-1,a),(b,b+1)),shown):
                if line is not None:
                    row["lines"][key] = line.round(1).tolist()
                    row["status"] = "partial"
                    given["cases"][case].setdefault("assignments",[]).append(
                        dict(cord=0,frame=i,line=key,between=[ids[k] for k in pair],whole=True,
                             evidence="直线到达手的边缘，绳随后绕过手"))
    given["cases"][case].get("assignments",[]).sort(key=lambda row:(row["frame"],row["line"]))
    return packed(files,table,given,rules)


def around_project(file, folder, division, base, *, hypothesis=None, lines=None, without=()):
    """Lead the string round a hand wherever the picture shows it there. Returns new layers and the wraps.

    `lines` are those already read from the clip along this replay. Wraps near the exposures `without` are left out.
    """
    spec = lookup(file,division,folder,hypothesis=hypothesis)
    _single(spec,[base],division)
    files,case = sources(folder),spec.provenance["hypothesis"]
    frames,scale,rope = [f.model_dump() for f in base.frames],spec["pixelsPerMeter"],spec.ropes[0]
    balls = [np.asarray(p[:2],float) for p in rope["ball"]]
    data = calibrated_tracks(file,lambda n:None,spec)
    old = expand(resolve(files,hypothesis)[0]["tracks"][0]["routes"],len(frames))
    found = [wrap for wrap in wraps(old,frames,data.points,balls,lines or read_lines(file,frames,spec),scale)
             if not _touches(wrap,without)]
    while found:
        rows = list(old)
        for wrap in found:
            for i in range(wrap.first,wrap.last+1):
                if any(old[i][a].id == wrap.visit for a,_ in visits(old[i])):
                    rows[i] = turn(rows[i],wrap)
        for wrap in found:
            _let_go(rows,wrap,frames,rope["cordLength"]-SPARE)
        rows = connect(rows,frames,rope["cordLength"]-SPARE)
        made = write([files],case,rows,[0]*len(old),[a == b for a,b in zip(rows,old)])
        made = _draw(made,case,rename(rows)[0],found)
        bad = _reachable(data,made,hypothesis)
        fits = [wrap for wrap in found if not _touches(wrap,bad)]
        if len(fits) == len(found):
            return made,found
        found = fits
    return files,[]
