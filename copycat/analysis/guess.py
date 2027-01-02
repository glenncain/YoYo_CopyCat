"""Try other routes of the string, and keep those that the picture and the motion support together.

Every exposure gets a handful of guesses: the route it has, those of nearby exposures,
and each of them with one support more or less. A guess is judged by the lines it
explains and by Newton's second law, which needs the string to pull the yo-yo and the
counterweight where they really go. The best sequence changes one support at a time,
and only where a tight string can come to that support or leave it.
"""
import json
from typing import NamedTuple

import numpy as np

from copycat.analysis.analyze import calibrated_tracks
from copycat.analysis.calibration import lookup
from copycat.analysis.project import packed, resolve, sources
from copycat.analysis.refine import (SPARE, Visit, _cover, _need, _place, _reachable, _single, _support, connect, expand,
                                     read_lines, rename, support, write)
from copycat.analysis.trace import PREFIX, wrapped
from copycat.checks.linecheck import project_points
from copycat.motion import CATALOG, ball_profile, contact_id, reference
from copycat.physics.cable import crossed, explain, sweep, turns
from copycat.physics.forces import GRAVITY, acceleration, usable

AROUND = 6                      # routes of exposures this close are guesses for each other
NEW = ("L7","R7","Y0")          # supports that a guess may add
NEAR = .02                      # a line this close to a straight piece shows it, metres
HELD = dict(Y0=.035,CW=.03)     # a body this close to a hand is held, and its motion says nothing, metres
FULL = 1.                       # a load of this many weights counts in full
# Cost of a route that leaves the motion of a body unexplained, in units of line support.
UNEXPLAINED = dict(Y0=.5,CW=.3)
EXTRA,STAY = .05,.12            # cost of every support, and advantage of the route that is already there
CHANGE,JUMP,LEAP = .3,.3,.15    # cost of a change, of one that the string has to jump for, and the full jump in metres
THROUGH = .5                    # cost of a string that passes through its support
TOO_LONG = 5.                   # cost of every metre that the string does not have
GAIN = .15                      # a new route has to be this much better over its exposures
# The motion of fewer exposures is not enough. There the picture has to gain by this much.
MOMENT,SEEN = 3,.1
# Lines this far from a strand still belong to it if the support is only misplaced. Seen so, a wrong route gains nothing.
WIDE,WORSE = .04,.02
LOOSE = .5                      # a route that leaves this share of the string loose cannot give up more of it
SHOWN = .45                     # share of a piece that lines have to show before it is drawn on them


class Guess(NamedTuple):
    row: list
    points: np.ndarray      # supports in the play plane, metres
    turns: np.ndarray
    seen: float             # support of the picture alone
    worth: float
    given: bool


def key(row):
    return tuple(contact_id(v.node) for v in row)


def without(row, j):
    """The row with support j released. Guides on both of its strands go with it."""
    return [*row[:j],row[j+1]._replace(before=()),*row[j+2:]]


def guesses(rows, i, nodes):
    """Routes worth a look in one exposure, its own first."""
    out = {key(rows[i]):rows[i]}
    for j in range(max(0,i-AROUND),min(len(rows),i+AROUND+1)):
        out.setdefault(key(rows[j]),[v._replace(before=()) for v in rows[j]])
    for row in list(out.values()):
        for j in range(1,len(row)-1):
            less = without(row,j)
            out.setdefault(key(less),less)
        for j in range(1,len(row)):
            for name,node in nodes.items():
                if name not in (reference(row[j-1].node),reference(row[j].node)):
                    more = [*row[:j],Visit(f"{row[j].id}_g{name}",node),row[j]._replace(before=()),*row[j+1:]]
                    out.setdefault(key(more),more)
    return out


def loads(frames, division):
    """Force that the motion of each free body needs in every exposure, in units of its weight, and its mass."""
    times = np.array([f["t"] for f in frames],float)
    tracks = dict(Y0=([f["balls"][0] for f in frames],[(f.get("confidence") or [None])[0] for f in frames],
                      ball_profile(division)["massGrams"]),
                  CW=([f["weight"] for f in frames],[f.get("weightConfidence") for f in frames],
                      CATALOG["counterweight"]["massGrams"]))
    out = [{} for _ in frames]
    for name,(track,scores,grams) in tracks.items():
        track = np.array(track,float)[:,:2]
        motion = acceleration(track,times,usable(track,scores))
        for row,frame,at,each in zip(out,frames,track,motion):
            hands = np.vstack([frame["L"],frame["R"]])[:,:2]
            if not np.isnan(each).any() and np.linalg.norm(hands-at,axis=1).min() > HELD[name]:
                row[name] = (each-GRAVITY)/-GRAVITY[1],grams/1000
    return out


def judge(row, frame, load, lines, ball, scale, total, solved=None):
    """One guess. `solved` is the support of the replay, if the guess is its own route."""
    points = np.array([_place(frame,v.node) for v in row])
    shown = project_points(points,frame["balls"][0],ball,scale)
    seen = _support(shown,lines,scale,NEAR)
    if solved is not None:
        seen = max(seen,solved)
    worth = seen-EXTRA*len(row)
    missed,_ = explain([reference(v.node) for v in row],points[:,:2],load)
    for name,share in missed.items():
        worth -= UNEXPLAINED[name]*share*min(1,np.linalg.norm(load[name][0])/FULL)
    worth -= TOO_LONG*max(0,_need(frame,[v.node for v in row])-total)
    return Guess(row,points[:,:2],turns(points[:,:2]),seen,worth,solved is not None)


def _change(long, short):
    """The support by which two keys differ, or none."""
    return next((j for j in range(1,len(long)-1) if long[:j]+long[j+1:] == short),None)


def best(tables):
    """The best sequence of guesses, one key for every exposure."""
    def step(before, after, a, b):
        if a == b:
            return THROUGH*crossed(before[a].turns,after[b].turns)
        long,short = (a,b) if len(a) > len(b) else (b,a)
        j = _change(long,short)
        # The string met the support in one of the two exposures, or between them.
        jump = min(sweep(table[long].points,j) for table in (before,after) if long in table)
        return CHANGE+JUMP*min(1,jump/LEAP)
    total,back = {k:g.worth+STAY*g.given for k,g in tables[0].items()},[]
    for before,after in zip(tables,tables[1:]):
        longer = {}
        for a in total:
            for j in range(1,len(a)-1):
                longer.setdefault(a[:j]+a[j+1:],[]).append(a)
        new,link = {},{}
        for b,guess in after.items():
            shorter = [b[:j]+b[j+1:] for j in range(1,len(b)-1)]
            old = [a for a in dict.fromkeys([b,*shorter,*longer.get(b,[])]) if a in total]
            if old:
                scores = [total[a]-step(before,after,a,b) for a in old]
                k = int(np.argmax(scores))
                new[b],link[b] = scores[k]+guess.worth+STAY*guess.given,old[k]
        total = new
        back.append(link)
    k = max(total,key=total.get)
    path = [k]
    for link in reversed(back):
        k = link[k]
        path.append(k)
    return path[::-1]


def improved(tables, path):
    """Stretches of new routes that are clearly better than what was there."""
    own = [next(k for k,g in table.items() if g.given) for table in tables]
    new = np.flatnonzero([a != b for a,b in zip(own,path)])
    runs = np.split(new,np.flatnonzero(np.diff(new) > 1)+1) if len(new) else []

    def gain(run, field):
        return np.array([getattr(tables[i][path[i]],field)-getattr(tables[i][own[i]],field) for i in run])

    return [list(map(int,run)) for run in runs
            if gain(run,"worth").mean() >= GAIN and (len(run) >= MOMENT or gain(run,"seen").mean() >= SEEN)]


def piece(lines, a, b, scale):
    """A straight piece where the picture shows it, otherwise from support to support."""
    if lines:
        cover,_ = _cover(lines,a,b,scale)
        size = np.linalg.norm(b-a)
        way = (b-a)/max(size,1e-6)
        x,off = (lines.points-a)@way/max(size,1e-6),(lines.points-a)@[-way[1],way[0]]
        on = (x > 0)&(x < 1)&(abs(off) < NEAR*scale)&(abs(lines.along@way) > .96)
        if cover > SHOWN and on.sum() > 3:
            shift = np.average(off[on],weights=lines.weight[on])*np.array([-way[1],way[0]])
            return np.array([a,a+.1*(b-a)+shift,a+.9*(b-a)+shift,b])
    return np.array([a,b])


def _draw(files, case, rows, old, runs, frames, balls, lines, scale):
    """Mark the new pieces of string as straight lines."""
    table,given,rules = (json.loads(files[k]) for k in ("observations","hypotheses","constraints"))
    for i in (i for run in runs for i in run):
        had,row,notes = {key(pair) for pair in zip(old[i],old[i][1:])},rows[i],table["observations"][i]
        if notes["status"] == "visible":
            continue
        shown = project_points(np.array([_place(frames[i],v.node) for v in row]),frames[i]["balls"][0],balls[i],scale)
        for k,pair in enumerate(zip(row,row[1:])):
            ends = shown[k:k+2]
            if key(pair) in had or reference(pair[0].node) == reference(pair[1].node) or not (
                    (ends >= 0)&(ends <= 1280)).all():
                continue
            name = f"{PREFIX}route-{pair[0].id}-{pair[1].id}"
            notes["lines"][name] = piece(lines[i],*ends,scale).round(1).tolist()
            notes["status"] = "partial"
            given["cases"][case].setdefault("assignments",[]).append(
                dict(cord=0,frame=i,line=name,between=[v.id for v in pair],whole=True,
                     evidence="细线和球、配重的受力都支持绳经过这两个支点"))
    given["cases"][case].get("assignments",[]).sort(key=lambda row:(row["frame"],row["line"]))
    return packed(files,table,given,rules)


def guess_project(file, folder, division, base, *, hypothesis=None, lines=None, without=(),
                  cache=None):
    """Correct the route wherever another one is clearly better. Returns new layers and the changed stretches.

    `lines` are those already read from the clip along this replay. Stretches near the exposures `without` stay.
    """
    spec = lookup(file,division,folder,hypothesis=hypothesis)
    _single(spec,[base],division)
    files,case = sources(folder),spec.provenance["hypothesis"]
    frames,scale,rope = [f.model_dump() for f in base.frames],spec["pixelsPerMeter"],spec.ropes[0]
    balls,total = [np.asarray(p[:2],float) for p in rope["ball"]],rope["cordLength"]-SPARE
    lines = lines or read_lines(file,frames,spec)
    old = expand(resolve(files,hypothesis)[0]["tracks"][0]["routes"],len(frames))
    runs = find(old,frames,balls,lines,scale,total,division,wrapped(rope.routes,rope["bodyWraps"],rope["guides"]))
    data = calibrated_tracks(file,lambda n:None,spec,cache) if runs else None
    closed = set(without)
    while runs := [(run,rows) for run,rows in runs if not any(run[0]-1 <= i <= run[-1]+1 for i in closed)]:
        rows = list(old)
        for run,new in runs:
            for i,row in zip(run,new):
                rows[i] = row
        rows = connect(rows,frames,total)
        made = write([files],case,rows,[0]*len(old),[a == b for a,b in zip(rows,old)])
        made = _draw(made,case,rename(rows)[0],old,[run for run,_ in runs],frames,balls,lines,scale)
        bad = _reachable(data,made,hypothesis)
        if not any(run[0]-1 <= i <= run[-1]+1 for run,_ in runs for i in bad):
            return made,[i for i,(a,b) in enumerate(zip(old,rows)) if a != b]
        closed |= bad
    return files,[]


def find(old, frames, balls, lines, scale, total, division, over):
    """Stretches with a better route, each with its new rows."""
    nodes = {name:next((v.node for row in old for v in row if reference(v.node) == name
                        and (not isinstance(v.node,dict) or v.node.get("side") in (None,"auto"))),name) for name in NEW}
    solved,tables = support(frames,balls,lines,scale),[]
    for i,(frame,load) in enumerate(zip(frames,loads(frames,division))):
        own = key(old[i])
        # A turn round the arm is not a support here, and a yo-yo in the hand hides its string.
        still = over[i] or "Y0" not in load and _held(frame)
        choice = {own:old[i]} if still else guesses(old,i,nodes)
        tables.append({k:judge(row,frame,load,lines[i],balls[i],scale,total,solved[i] if k == own else None)
                       for k,row in choice.items()})
    path = best(tables)

    return [(run,new) for run in improved(tables,path) if plausible(
        run,new := [tables[i][path[i]].row for i in run],old,frames,balls,lines,scale,total)]


def plausible(run, new, old, frames, balls, lines, scale, total):
    """Is the new route more than a better place for the same strands, and is the whole string still there?"""
    def wide(i, row):
        points = np.array([_place(frames[i],v.node) for v in row])
        return _support(project_points(points,frames[i]["balls"][0],balls[i],scale),lines[i],scale,WIDE)

    def used(rows):
        return np.mean([_need(frames[i],[v.node for v in row]) for i,row in zip(run,rows)])

    had,has = used([old[i] for i in run]),used(new)
    gain = np.mean([wide(i,row)-wide(i,old[i]) for i,row in zip(run,new)])
    return bool(gain >= -WORSE and (has >= had or has > LOOSE*total))


def _held(frame):
    hands = np.vstack([frame["L"],frame["R"]])[:,:2]
    return np.linalg.norm(hands-np.asarray(frame["balls"][0])[:2],axis=1).min() < HELD["Y0"]
