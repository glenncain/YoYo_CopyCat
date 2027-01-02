"""Let string hang loose only where there is a reason for it.

Something always pulls on a string in play, so between two supports it is straight.
It hangs loose only if the picture shows the loop, if the motion of the yo-yo and the
counterweight says that nothing pulls, or if the loop shows both shortly before and
shortly after and an arm hides it in between. Every other bow is left over from a
guess and becomes a straight strand.
"""
import json
from typing import NamedTuple

import numpy as np

from copycat.analysis.calibration import lookup
from copycat.analysis.project import packed, resolve, sources
from copycat.analysis.refine import _single, read_lines
from copycat.analysis.rope import even, unit
from copycat.analysis.trace import PREFIX, visit_ids, wrapped
from copycat.checks.linecheck import path_pins, project_points
from copycat.motion import ball_profile
from copycat.physics.cord import anchor, arc
from copycat.physics.forces import GRAVITY, SLACK, read_forces

BOW = .01           # a strand this far off its chord is not straight, metres
CLEAR = .03         # string this close to a hand, the yo-yo or the counterweight bends round it, metres
NEAR,TURN = .012,.92    # a line this close, in metres, and this parallel shows the strand
SEEN = .45          # share of a strand that the picture has to show
MEMORY = 4          # exposures over which a loop that shows before and after is remembered
VOTES = 2           # exposures to either side that have to agree
POINTS = 60


class Strand(NamedTuple):
    """One strand of one exposure: its bow, and what the picture and the motion say about it."""
    between: tuple
    ends: np.ndarray    # both supports in the picture
    bow: float
    loop: bool          # the picture shows the bow
    hangs: bool         # nothing pulls


def shown(points, lines, scale):
    """Share of a strand that lines show."""
    if not lines:
        return 0.
    string = even(points,max(8,int(arc(points)[-1]/4)))
    along = unit(np.gradient(string,axis=0))
    on = (np.linalg.norm(lines.points[:,None]-string[None],axis=2) < NEAR*scale)&(abs(lines.along@along.T) > TURN)
    return float((on*lines.weight[:,None]).max(0).mean())


def free(xyz, frame):
    """The part of a strand that touches nothing, and how far it bows. None if it is too short to tell."""
    s = arc(xyz)
    xyz = np.column_stack([np.interp(np.linspace(0,s[-1],POINTS),s,x) for x in xyz.T])
    solid = np.vstack([frame["L"],frame["R"],frame["balls"],[frame["weight"]]])
    inner = xyz[np.linalg.norm(xyz[:,None]-solid[None],axis=2).min(1) > CLEAR]
    if len(inner) < POINTS//8:
        return None
    chord = inner[-1]-inner[0]
    size = np.linalg.norm(chord)
    if size < 2*CLEAR:
        return None
    return inner,np.linalg.norm(np.cross(inner-inner[0],chord),axis=1).max()/size


def strands(frames, visits, over, balls, lines, scale, division):
    """Every free strand of a solved clip, from exposure to strands."""
    light = -SLACK*GRAVITY[1]*ball_profile(division)["massGrams"]/1000
    out = []
    for i,(frame,force) in enumerate(zip(frames,read_forces(frames,0,division))):
        path,row = frame["strings"][0],{}
        pins,xyz = list(path_pins(path)),np.array([anchor(frame,key) for key in path],float)
        if len(pins) != len(visits[i]):
            raise ValueError("所用回放与标定的绳路不同，先用这份标定求解")
        view = frame["balls"][0],balls[i],scale
        for k,(a,b) in enumerate(zip(pins,pins[1:])):
            part = None if k in over[i] or path[a] == path[b] else free(xyz[a:b+1],frame)
            if part is None:
                continue
            inner,bow = part
            bent = project_points(inner,*view)
            chord = bent[0]+np.linspace(0,1,POINTS)[:,None]*(bent[-1]-bent[0])
            seen = shown(bent,lines[i],scale)
            pull = force.pull[k] if len(force.pull) == len(pins)-1 else None
            row[tuple(visits[i][k:k+2])] = Strand(
                tuple(visits[i][k:k+2]),project_points(xyz[[a,b]],*view),bow,
                bow > BOW and seen > max(SEEN,shown(chord,lines[i],scale)),pull is not None and pull < light)
        out.append(row)
    return out


def unearned(rows):
    """Strands that bow without a reason, as pairs of exposure and supports."""
    def reason(i, key):
        near = [(j,rows[j].get(key)) for j in range(max(0,i-MEMORY),min(len(rows),i+MEMORY+1))]
        if any(s and s.loop for j,s in near if j <= i) and any(s and s.loop for j,s in near if j >= i):
            return True
        votes = [s.loop or s.hangs for j,s in near if s and abs(j-i) <= VOTES]
        return 2*sum(votes) > len(votes)
    return [(i,key) for i,row in enumerate(rows) for key,strand in row.items() if strand.bow > BOW and not reason(i,key)]


def tauten_project(file, folder, division, base, *, hypothesis=None, lines=None, without=()):
    """Draw every strand straight that bows without a reason. Returns new layers and the changed exposures.

    `lines` are those already read from the clip along this replay. Lines drawn by hand stay,
    and so do the exposures `without`.
    """
    spec = lookup(file,division,folder,hypothesis=hypothesis)
    _single(spec,[base],division)
    files,case = sources(folder),spec.provenance["hypothesis"]
    frames,rope = [f.model_dump() for f in base.frames],spec.ropes[0]
    visits = visit_ids(resolve(files,hypothesis)[0]["tracks"][0]["routes"],len(frames))
    rows = strands(frames,visits,wrapped(rope.routes,rope["bodyWraps"],rope["guides"]),
                   [np.asarray(p[:2],float) for p in rope["ball"]],lines or read_lines(file,frames,spec),
                   spec["pixelsPerMeter"],division)
    table,source,rules = (json.loads(files[k]) for k in ("observations","hypotheses","constraints"))
    given = source["cases"][case].setdefault("assignments",[])
    changed = set()
    for i,key in unearned(rows):
        row,ends = table["observations"][i],rows[i][key].ends
        mine = [a["line"] for a in given if a["frame"] == i and tuple(a.get("between",())) == key]
        if i in without or row["status"] == "visible" or any(not name.startswith(PREFIX) for name in mine) or not (
                (ends >= 0)&(ends <= 1280)).all():
            continue
        given[:] = [a for a in given if a["frame"] != i or a["line"] not in mine]
        for name in mine:
            del row["lines"][name]
        name = f"{PREFIX}taut-{key[0]}-{key[1]}"
        row["lines"][name] = ends.round(1).tolist()
        row["status"] = "partial"
        given.append(dict(cord=0,frame=i,line=name,between=list(key),whole=True,evidence="画面和受力都没有松弛的依据，按拉直处理"))
        changed.add(i)
    given.sort(key=lambda a:(a["frame"],a["line"]))
    return packed(files,table,source,rules),sorted(changed)
