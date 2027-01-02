"""Correct which finger holds the string and when it is picked up or let go.

Both are read from the picture. String-like lines are compared with the straight
strands that each finger, or each neighbouring moment of the route, would give.
The cord keeps its length, so an arrangement that needs more string is ruled out.

Several solved versions of one clip are judged the same way: every exposure is
taken from the version whose string the picture supports best.
"""
from dataclasses import dataclass
import difflib
import json
from typing import NamedTuple

import numpy as np

from copycat.analysis.calibration import lookup, pose_cords
from copycat.analysis.calibration_spec import FINGERS, visit_ref
from copycat.analysis.project import packed, resolve, sources
from copycat.analysis.lines import length
from copycat.analysis.rope import even, string_lines, unit
from copycat.analysis.timeline import layouts
from copycat.checks.linecheck import project_points
from copycat.motion import FrameError, contact_id, one_contact_change, reference
from copycat.physics.cord import anchor, arc

TIPS = (3,11,15,19)         # the joint before the tip of every finger but the index
HANDS = dict(L=91,R=112)    # first hand landmark in the pose
ALONG = .12                 # contact just past that joint
NARROW,WIDE = .012,.015     # a line this close to a straight strand shows it, and is explained by it, metres
SHORT = .06                 # shorter strands say nothing, metres
CLEAR = .15                 # a strand this long counts in full, metres
EXPLAINED,MOST = .7,1.2     # worth of one metre of explained line, and the length that counts
CHANGE,EXTRA = 1.,.15       # cost of changing fingers, and of every contact off the index in one exposure
SPARE,ROUND = .025,.012     # string kept back, and used up by going round one finger, metres
PASSES,TRIES = 8,8
MOVE = 5                    # a contact may move this many exposures
STAY = .1                   # advantage of the timing that is already there
LATE = .02                  # a line this close to the strand supports a neighbouring route, metres
OTHER,SWITCH = .05,.04      # advantage of the first version, and cost of changing versions


class Visit(NamedTuple):
    id: str
    node: object
    before: tuple = ()      # guides between the previous support and this one


@dataclass
class Lines:
    """String-like lines of one exposure as points, directions, weights, line numbers and the length of a point."""
    points: np.ndarray
    along: np.ndarray
    weight: np.ndarray
    owner: np.ndarray
    step: float

    @classmethod
    def of(cls, lines, scale):
        lines = [line for line in lines if line.string > .3]
        if not lines:
            return None
        parts = [even(line.points,max(3,int(length(line.points)/4))) for line in lines]
        return cls(np.vstack(parts),np.vstack([unit(np.gradient(p,axis=0)) for p in parts]),
                   np.repeat([min(1,line.string) for line in lines],[len(p) for p in parts]),
                   np.repeat(range(len(parts)),[len(p) for p in parts]),4/scale)


def read_lines(file, frames, spec):
    """String-like lines of a whole clip, one entry per exposure."""
    found = string_lines(file,frames,spec,0,len(frames)-1)[1]
    return [Lines.of(each,spec["pixelsPerMeter"]) for each in found]


def expand(routes, count):
    """The visits of every exposure."""
    rows = []
    for route,last,positions,ids,*_ in layouts(routes,0,count-1):
        row,at = [],0
        for j,name in zip(positions,ids):
            row.append(Visit(name,route["nodes"][j],tuple(route["nodes"][at:j])))
            at = j+1
        rows += [row]*(last-route["startFrame"]+1)
    return rows


def compress(rows):
    routes = []
    for i,row in enumerate(rows):
        ids,nodes = [v.id for v in row],[n for v in row for n in (*v.before,v.node)]
        if not routes or routes[-1]["ids"] != ids or routes[-1]["nodes"] != nodes:
            routes.append(dict(startFrame=i,ids=ids,nodes=nodes))
    return routes


def _one(a, b):
    return one_contact_change([v.node for v in a],[v.node for v in b])


def rename(rows):
    """Give a contact that goes on the same id. Also returns the new name of every id."""
    names = [{v.id:v.id for v in rows[0]}]
    for before,row in zip(rows,rows[1:]):
        a,b = ([contact_id(v.node) for v in r] for r in (before,row))
        earlier,ids,new = [names[-1][v.id] for v in before],[v.id for v in row],{}
        if a == b:
            pairs = [(j,j) for j in range(len(a))]
        else:
            less,more = sorted((a,b),key=len)
            few,many = (earlier,ids) if len(a) < len(b) else (ids,earlier)
            gone = max((j for j in range(len(more)) if more[:j]+more[j+1:] == less),
                       key=lambda j:sum(x == y for x,y in zip(many[:j]+many[j+1:],few)))
            kept = [j for j in range(len(more)) if j != gone]
            pairs = list(enumerate(kept)) if len(a) < len(b) else [(j,k) for k,j in enumerate(kept)]
        for j,k in pairs:
            new[ids[k]] = earlier[j]
        for name in ids:
            if name not in new:
                other = name
                while other in earlier or other in new.values() or other in ids and other != name:
                    other += "n"
                new[name] = other
        names.append(new)
    return [[v._replace(id=new[v.id]) for v in row] for row,new in zip(rows,names)],names


def _next_to(row, pair):
    ids = [v.id for v in row]
    return pair[0] in ids and pair[1] in ids and ids.index(pair[1]) == ids.index(pair[0])+1


def write(files, case, rows, origin, same):
    """Compose one project. `origin` names the version of every exposure, `same` tells where its route was kept."""
    tables,given,rules = ([json.loads(f[k]) for f in files] for k in ("observations","hypotheses","constraints"))
    rows,names = rename(rows)
    source,rule,table = given[0],rules[0],tables[0]
    table["observations"] = [tables[k]["observations"][i] for i,k in enumerate(origin)]
    track = source["tracks"][0]
    track.pop("timeline",None)
    track["routes"] = compress(rows)
    back = [{new:old for old,new in each.items()} for each in names]
    def holds(i, pair):
        return _next_to([v._replace(id=back[i][v.id]) for v in rows[i]],pair)
    kept = []
    for k,each in enumerate(given):
        for row in each["cases"][case].get("assignments",[]):
            i,pair = row["frame"],row.get("between")
            if origin[i] != k:
                continue
            if pair and not holds(i,pair):
                lines = table["observations"][i]["lines"]
                lines.pop(row["line"],None)
                table["observations"][i]["status"] = "partial" if lines else "uncertain"
            else:
                kept.append(dict(row,between=[names[i][x] for x in pair]) if pair else row)
    source["cases"][case]["assignments"] = sorted(kept,key=lambda row:(row["frame"],row["line"]))
    spans = []
    for k,each in enumerate(rules):
        for span in each["tracks"][0].get("straightSpans",[]):
            pair,run = span["between"],None
            for i in range(span["start"],span["end"]+2):
                fits = i <= span["end"] and origin[i] == k and same[i] and holds(i,pair)
                key = fits and ([names[i][x] for x in pair],[v.id for v in rows[i]].index(names[i][pair[0]]))
                if run and key != run[1]:
                    spans.append(dict(span,start=run[0],end=i-1,between=run[1][0]))
                    run = None
                if fits and not run:
                    run = i,key
    if spans or "straightSpans" in rule["tracks"][0]:
        rule["tracks"][0]["straightSpans"] = sorted(spans,key=lambda span:span["start"])
    return packed(files[0],table,source,rule)


def _joint(frame, name):
    return np.array(frame[name[0]][int(name[1:])],float)


def _place(frame, node):
    """Where a support lies on the solved hand, in metres."""
    name = reference(node)
    if name not in FINGERS:
        return np.array(anchor(frame,name),float)
    at,along = _joint(frame,name),node.get("along",0) if isinstance(node,dict) else 0
    return at+along*(_joint(frame,f"{name[0]}{int(name[1:])+1}")-at) if int(name[1:])%4 else at


def _need(frame, nodes):
    """String that runs straight from support to support, with the turns round the fingers."""
    points = np.array([_place(frame,node) for node in nodes])
    return arc(points)[-1]+ROUND*sum(reference(node) in FINGERS for node in nodes)


def _cover(lines, a, b, scale):
    """How well lines show the straight strand from a to b, and which of their points lie on it."""
    size = np.linalg.norm(b-a)
    if size < SHORT*scale:
        return 0.,np.zeros(len(lines.points),bool)
    way = (b-a)/size
    x,off = (lines.points-a)@way/size,abs((lines.points-a)@[-way[1],way[0]])/scale
    turn = abs(lines.along@way)
    on = (x > 0)&(x < 1)&(off < NARROW)&(turn > .96)
    bins = np.zeros(max(6,int(size/(.02*scale))))
    np.maximum.at(bins,(x[on]*len(bins)).astype(int),lines.weight[on])
    return bins.mean()*min(1,size/scale/CLEAR),(x > -.05)&(x < 1.05)&(off < WIDE)&(turn > .94)


class Grasp(NamedTuple):
    """The fingers where the string reaches and leaves a hand, as positions in TIPS from one. Zero is the finger it had."""
    enter: int
    leave: int


GRASPS = [Grasp(a,b) for a in range(len(TIPS)+1) for b in range(len(TIPS)+1)]
ENTER,LEAVE = np.array(GRASPS).T
COST = EXTRA*np.where(ENTER == LEAVE,ENTER > 0,(ENTER > 0).astype(int)+(LEAVE > 0))


def _tip(visit, finger):
    return dict(type="support",joint=f"{reference(visit.node)[0]}{TIPS[finger-1]}",along=ALONG,side="auto",layer=0,
                evidence="画面中的细线止于该指")


def hold(visit, grasp):
    """The contacts of one hand visit with the chosen fingers."""
    a,b = grasp
    if a == b == 0:
        return [visit]
    if a == b:
        return [Visit(f"{visit.id}_f{TIPS[a-1]}",_tip(visit,a),visit.before)]
    row = [Visit(f"{visit.id}_i{TIPS[a-1]}",_tip(visit,a))] if a else []
    row += [] if a and b else [visit._replace(before=())]
    row += [Visit(f"{visit.id}_o{TIPS[b-1]}",_tip(visit,b))] if b else []
    return [row[0]._replace(before=visit.before),*row[1:]]


class Hands:
    """What the picture says about every pair of neighbouring supports in one exposure."""
    def __init__(self, frame, row, marks, ball, scale, lines):
        nodes = [v.node for v in row]
        self.frame,self.row,self.lines = frame,row,lines
        seen = project_points(np.array([_place(frame,n) for n in nodes]),frame["balls"][0],ball,scale)
        # A finger that already differs from the index was chosen on purpose.
        self.free = [reference(n) in ("L7","R7") for n in nodes]
        at = [np.vstack([p,marks[[HANDS[reference(n)[0]]+c for c in TIPS]]]) if free else p[None]
              for p,n,free in zip(seen,nodes,self.free)]
        self.places = [np.vstack([_place(frame,n),*([_joint(frame,f"{reference(n)[0]}{c}") for c in TIPS] if free else [])])
                       for n,free in zip(nodes,self.free)]
        self.pairs = []
        for a,b in zip(at,at[1:]) if lines else ():
            found = [[_cover(lines,p,q,scale) for q in b] for p in a]
            self.pairs.append((np.array([[v for v,_ in r] for r in found]),np.array([[on for _,on in r] for r in found])))

    def needs(self, grasps):
        points = []
        for at,(a,b) in zip(self.places,grasps):
            points += [at[a]] if a == b else [at[a],at[b]]
        return arc(np.array(points))[-1]+ROUND*sum(reference(v.node) in FINGERS for v in self.row)

    def worth(self, j, grasps, most):
        """Worth of every grasp of visit j while the other visits keep theirs."""
        out = -COST.copy()
        if not self.pairs:
            return out
        other = np.zeros(len(self.lines.points),bool)
        for k,(_,on) in enumerate(self.pairs):
            if k not in (j-1,j):
                other |= on[grasps[k].leave,grasps[k+1].enter]
        shown = np.broadcast_to(other,(len(GRASPS),len(other)))
        if j:
            cover,on = (x[grasps[j-1].leave] for x in self.pairs[j-1])
            out,shown = out+cover[ENTER],shown|on[ENTER]
        if j < len(self.pairs):
            cover,on = (x[:,grasps[j+1].enter] for x in self.pairs[j])
            out,shown = out+cover[LEAVE],shown|on[LEAVE]
        out += EXPLAINED*np.minimum(shown@(self.lines.weight*self.lines.step),MOST)
        need = np.array([self.needs([*grasps[:j],g,*grasps[j+1:]]) for g in GRASPS])
        limit = max(most,self.needs([GRASPS[0]]*len(grasps)))
        return out-np.where(need > limit,5+20*(need-limit),0)


def choose_fingers(hands, most, closed=()):
    """A grasp for every visit of every exposure, steady in time and supported by the picture."""
    chosen = [[GRASPS[0]]*len(h.row) for h in hands]
    runs,last = [],{}
    for i,h in enumerate(hands):
        now = {}
        for j,(v,free) in enumerate(zip(h.row,h.free)):
            if free:
                now[v.id] = last.get(v.id,[])
                if not now[v.id]:
                    runs.append(now[v.id])
                now[v.id].append((i,j))
        last = now
    for _ in range(PASSES):
        changed = False
        for run in runs:
            worth = np.array([hands[i].worth(j,chosen[i],most) for i,j in run])
            for row,(i,_) in zip(worth,run):
                if i in closed:
                    row[1:] -= 99
            total,back = worth[0].copy(),[]
            for row in worth[1:]:
                best = int(total.argmax())
                back.append(np.where(total >= total[best]-CHANGE,np.arange(len(total)),best))
                total = np.maximum(total,total[best]-CHANGE)+row
            pick = int(total.argmax())
            path = [pick]
            for step in reversed(back):
                pick = int(step[pick])
                path.append(pick)
            for (i,j),pick in zip(run,reversed(path)):
                changed |= chosen[i][j] != GRASPS[pick]
                chosen[i][j] = GRASPS[pick]
        if not changed:
            break
    return chosen


def _steps(old, new, frame, most):
    """Arrangements from one to the other with one contact changed at a time, in the order that needs less string."""
    def way(a, b, let_go=False):
        # The ends of the string stay the ends.
        keys = ([contact_id(v.node) for v in r[:-1]]+["end"] for r in (a,b))
        codes = difflib.SequenceMatcher(None,*keys,autojunk=False).get_opcodes()
        now,out = list(a),[]
        for tag,i,j,k,m in reversed(codes):
            if tag == "equal":
                continue
            gone = range(j-1,i-1,-1)
            if let_go:
                for x in gone:
                    del now[x]
                    out.append(list(now))
            for x in range(m-1,k-1,-1):
                now.insert(i if let_go else j,b[x])
                out.append(list(now))
            if not let_go:
                for x in gone:
                    del now[x]
                    out.append(list(now))
        return out
    # Where the string is too short to hold both, it leaves the old contacts first.
    options = [way(old,new)[:-1],way(new,old)[-2::-1],way(old,new,True)[:-1]]
    best = min(options,key=lambda rows:max([max(0,_need(frame,[v.node for v in r])-most) for r in rows],default=0))
    for row in best:
        seen = set()
        for k,v in enumerate(row):
            name = v.id
            while name in seen:
                name += "r"
            seen.add(name)
            row[k] = v._replace(id=name)
    return best


def connect(rows, frames, most):
    """Spread simultaneous changes over the following exposures."""
    rows = [list(r) for r in rows]
    for i in range(1,len(rows)):
        if not _one(rows[i-1],rows[i]):
            for k,row in enumerate(_steps(rows[i-1],rows[i],frames[i],most),i):
                if k < len(rows):
                    rows[k] = row
    return rows


def _support(points, lines, scale, near):
    """Share of a string that lines show, plus the lines it explains."""
    if not lines:
        return 0.
    string = even(points,max(8,int(length(points)/5)))
    along = unit(np.gradient(string,axis=0))
    on = (np.linalg.norm(lines.points[:,None]-string[None],axis=2) < near*scale)&(abs(lines.along@along.T) > .9)
    return (on*lines.weight[:,None]).max(0).mean()+.5*(on.any(1)*lines.weight).sum()*lines.step


def retime(rows, frames, lines, balls, scale, total, closed=()):
    """Start every arrangement where the picture fits it best, in the same order and a few exposures away at most."""
    count = len(rows)
    starts = [0]+[i for i in range(1,count) if rows[i] != rows[i-1]]
    stops = starts[1:]+[count]
    worth = np.full((count,len(starts)),-9.)
    for r,(first,stop) in enumerate(zip(starts,stops)):
        nodes = [v.node for v in rows[first]]
        for i in range(max(0,first-MOVE),min(count,stop+MOVE)):
            here = first <= i < stop
            if i in closed and not here:
                continue
            points = np.array([_place(frames[i],n) for n in nodes])
            shown = project_points(points,frames[i]["balls"][0],balls[i],scale)
            worth[i,r] = _support(shown,lines[i],scale,LATE)+(STAY if here else -20*max(0,_need(frames[i],nodes)-total))
    best = np.r_[worth[0,0],np.full(len(starts)-1,-np.inf)]
    back = []
    for row in worth[1:]:
        before = np.r_[-np.inf,best[:-1]]
        back.append(before > best)
        best = np.maximum(best,before)+row
    r = len(starts)-1
    path = [r]
    for step in reversed(back):
        r -= int(step[r])
        path.append(r)
    return [rows[starts[r]] for r in reversed(path)]


def _reachable(data, files, hypothesis):
    """Exposures in which the string would have to be longer than it is, or a hand is in its way."""
    _,plan = resolve(files,hypothesis)
    try:
        pose_cords(data.points,data.scores,data.times,plan)
    except FrameError as err:
        return set(err.reasons)
    return set()


def _single(spec, clips, division):
    if division != "5A":
        raise ValueError("修正握点和比较版本只用于 5A")
    for clip in clips:
        if clip.division != division or len(clip.frames) != len(spec.axes):
            raise ValueError("所用回放与标定的组别或帧数不一致")


def refine_project(file, folder, division, base, *, hypothesis=None, fingers=False, lines=None):
    """Correct the timing, and the fingers if asked, along an earlier replay. Returns a new set of project layers and the counts.

    `lines` are those already read from the clip along this replay.
    """
    from copycat.analysis.analyze import calibrated_tracks
    spec = lookup(file,division,folder,hypothesis=hypothesis)
    _single(spec,[base],division)
    files,case = sources(folder),spec.provenance["hypothesis"]
    routes = resolve(files,hypothesis)[0]["tracks"][0]["routes"]
    frames,scale,rope = [f.model_dump() for f in base.frames],spec["pixelsPerMeter"],spec.ropes[0]
    balls = [np.asarray(p[:2],float) for p in rope["ball"]]
    lines = lines or read_lines(file,frames,spec)
    data = calibrated_tracks(file,lambda n:None,spec)
    old,total = expand(routes,len(frames)),rope["cordLength"]
    hands = [Hands(*each[:4],scale,each[4]) for each in zip(frames,old,data.points,balls,lines)] if fingers else []
    closed,rows,other = set(),old,0
    for turn in range(TRIES):
        if fingers:
            chosen = choose_fingers(hands,total-SPARE,closed)
            other = sum(any(g != GRASPS[0] for g in row) for row in chosen)
            rows = connect([[c for v,g in zip(row,grasps) for c in hold(v,g)] for row,grasps in zip(old,chosen)],
                           frames,total-SPARE)
        moved = retime(rows,frames,lines,balls,scale,total,closed)
        made = write([files],case,moved,[0]*len(old),[a == b for a,b in zip(moved,old)])
        bad = _reachable(data,made,hypothesis)
        if not bad:
            break
        # A change nearby can still reach into a closed exposure, so its surroundings are closed next.
        closed |= bad|{i+d for i in bad&closed for d in range(-3*turn,3*turn+1)}
    else:
        raise ValueError("修正后的绳路仍有帧放不下整根绳，请先复核绳长和支点")
    return made,dict(otherFingers=other,
                     retimed=sum(a != b for a,b in zip(moved,rows)),unreachable=sorted(closed))


def support(frames, balls, lines, scale):
    """How well the lines of every exposure support a solved string."""
    return np.array([_support(project_points(np.array([anchor(f,k) for k in f["strings"][0]]),f["balls"][0],ball,scale),
                              found,scale,WIDE) for f,ball,found in zip(frames,balls,lines)])


def choose_project(file, folders, division, bases, *, hypothesis=None, lines=None):
    """Take every exposure from the version whose solved string the picture supports best."""
    specs = [lookup(file,division,folder,hypothesis=hypothesis) for folder in folders]
    _single(specs[0],bases,division)
    spec,count = specs[0],len(specs[0].axes)
    scale,balls = spec["pixelsPerMeter"],[np.asarray(p[:2],float) for p in spec.ropes[0]["ball"]]
    files,case = [sources(folder) for folder in folders],spec.provenance["hypothesis"]
    rows = [expand(resolve(f,hypothesis)[0]["tracks"][0]["routes"],count) for f in files]
    clips = [[f.model_dump() for f in base.frames] for base in bases]
    lines = lines or read_lines(file,clips[0],spec)
    worth = np.array([np.convolve(support(clip,balls,lines,scale),np.ones(3)/3,"same") for clip in clips])
    worth[0] += OTHER
    best,back = worth[:,0],[]
    for i in range(1,count):
        step = np.array([[best[a]-(0 if a == b else SWITCH if _one(rows[a][i-1],rows[b][i]) else np.inf)
                          for b in range(len(rows))] for a in range(len(rows))])
        back.append(step.argmax(0))
        best = step.max(0)+worth[:,i]
    k = int(best.argmax())
    origin = [k]
    for step in reversed(back):
        k = int(step[k])
        origin.append(k)
    origin.reverse()
    made = write(files,case,[rows[k][i] for i,k in enumerate(origin)],origin,[True]*count)
    resolve(made,hypothesis)
    return made,dict(frames=[origin.count(k) for k in range(len(rows))])
