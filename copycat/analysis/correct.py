"""Apply points dragged over the source video to a finished replay."""
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from copycat.analysis.calibration_spec import CalibrationPlan
from copycat.analysis.splice import splice
from copycat.motion import DIVISIONS, RIG, Motion, Record, ball_profile, cross_mount_runs
from copycat.physics.cord import anchor, arc
from copycat.rig.skeleton import filtered

# A lone correction fades out over this many frames on each side.
FADE = 4
# Corrections closer than this belong to the same movement.
JOIN = 15
SIMPLIFY = .004
SUPPORT_ARC = .02
PIXELS = 200.
# Half the length of string held at a dragged point.
HELD = .04


class DraggedPoint(Record):
    frame: Annotated[int, Field(ge=0)]
    target: Literal["Y0", "Y1", "CW", "cord0", "cord1"]
    x: float = Field(description="分析画面像素，与原片同向")
    y: float
    at: Annotated[float, Field(gt=0, lt=1)] | None = Field(
        None, description="被拖动的点在该绳三维折线上的弧长比例，仅用于 cord0 和 cord1")


class Correction(Record):
    points: Annotated[list[DraggedPoint], Field(min_length=1, max_length=2000)]


class View(Record):
    """Per-frame similarity between the replay's XY plane and the analysis raster."""
    width: int
    height: int
    origin: list[tuple[float, float]]
    scale: list[float]

    def world(self, frame, x, y):
        (ox,oy),scale = self.origin[frame],self.scale[frame]
        return np.array([(x-ox)/scale,(oy-y)/scale])


def view_of(clip, points, spans, size):
    """Recover the projection used by the automatic lift or by a calibrated rig."""
    count = len(clip.frames)
    if len(points) != count:
        raise ValueError("回放与原片的采样帧数不同，无法对照修正")
    shoulders = points[:,[5,6]].mean(1)
    if clip.source == "estimate":
        origin,scale = shoulders,np.asarray(spans)/RIG["shoulders"]
    else:
        # The rig pins each grip to its measured pixels. Limb lengths are
        # normalized, so no other joint preserves the clip's single scale.
        origin = filtered(shoulders,2)
        tied = {path[0][0] for path in clip.frames[0].strings if path[0] != "CW"}
        world,pixel = [],[]
        for side,base in (("L",91),("R",112)):
            joint = 10 if side in tied else 7
            world.append(np.array([getattr(f,side)[joint][:2] for f in clip.frames]))
            pixel.append((points[:,base+joint]-origin)*[1,-1])
        world,pixel = np.concatenate(world),np.concatenate(pixel)
        weight = np.ones(len(world))
        for _ in range(12):
            fit = (weight[:,None]*pixel*world).sum()/(weight[:,None]*world*world).sum()
            weight = 1/np.maximum(3.,np.linalg.norm(pixel-fit*world,axis=1))
        scale = np.full(count,fit)
    return View(width=size[0],height=size[1],origin=origin.round(3).tolist(),scale=scale.round(5).tolist())


def relearns(clip):
    """An automatic draft is tracked again, because its string follows guessed contacts."""
    return clip.source == "estimate" and DIVISIONS[clip.division]["counterweight"]


def tracking_marks(clip, points):
    """Confirmed centres for the automatic tracker, which relearns their look."""
    rows = {}
    for p in points:
        if p.frame >= len(clip.frames) or p.target not in ("Y0","CW") or p.at is not None:
            raise ValueError("修正点不属于此回放")
        rows.setdefault(p.frame,{})[p.target] = [p.x,p.y,1.]
    return [(i,row.get("Y0"),row.get("CW")) for i,row in sorted(rows.items())]


def spread(keys, count):
    """Interpolate offsets between nearby corrections and fade beyond them."""
    offsets = np.zeros((count,2))
    order = sorted(keys)
    for i in order:
        offsets[i] = keys[i]
    for a,b in zip([None,*order],[*order,None]):
        if a is not None and b is not None and b-a <= JOIN:
            for i in range(a+1,b):
                offsets[i] = ((b-i)*keys[a]+(i-a)*keys[b])/(b-a)
            continue
        for start,step in ((a,1),(b,-1)):
            if start is None:
                continue
            for k in range(1,FADE+1):
                i = start+step*k
                if 0 <= i < count and i not in keys:
                    offsets[i] = offsets[i]+keys[start]*(1-k/(FADE+1))
    return offsets


def _simplify(points):
    """Douglas-Peucker on a free span, keeping the ends."""
    if len(points) < 3:
        return points
    a,b = points[0],points[-1]
    axis = b-a
    u = np.clip((points-a)@axis/max(axis@axis,1e-12),0,1)
    gaps = np.linalg.norm(points-a-u[:,None]*axis,axis=1)
    k = int(gaps.argmax())
    if gaps[k] < SIMPLIFY:
        return points[[0,-1]]
    return np.concatenate([_simplify(points[:k+1])[:-1],_simplify(points[k:])])


def _open(frame, k, radius):
    """Return hard visits and the guides between them, without solver-made contact arcs."""
    path = frame["strings"][k]
    xyz = np.array([anchor(frame,key) for key in path])
    pins = [j for j,key in enumerate(path) if isinstance(key,(str,dict))]
    if pins[-1] != len(path)-1:
        pins.append(len(path)-1)
    spans = []
    for a,b in zip(pins,pins[1:]):
        points = xyz[a:b+1]
        limits = [radius if isinstance(path[j],str) and path[j][0]=="Y" else SUPPORT_ARC for j in (a,b)]
        keep = [0,*(j for j in range(1,len(points)-1)
                    if np.linalg.norm(points[j]-points[0])>limits[0]
                    and np.linalg.norm(points[j]-points[-1])>limits[1]),len(points)-1]
        spans.append(_simplify(points[keep]))
    return pins,spans


def _pixel(x, y):
    """A synthetic raster for the plan. Only distances from the ball matter."""
    return [640+PIXELS*float(x),640-PIXELS*float(y)]


def _plan(clip, frames, bends):
    """The replay's own contacts and material. Dragged string points are its only lines."""
    count = len(frames)
    first = clip.frames[0]
    if first.wound is None:
        raise ValueError("该回放没有卷绕记录，请用原片重新解析后再修正")
    def node(key):
        if isinstance(key,dict):
            return dict(type="support",evidence="沿用原回放",**{k:key[k] for k in ("joint","along","side","layer")})
        return key
    tracks = []
    for k in range(len(first.strings)):
        routes,guides = [],{}
        for i,f in enumerate(frames):
            nodes = [node(key) for key in f["strings"][k] if isinstance(key,(str,dict))]
            if not isinstance(f["strings"][k][-1],(str,dict)):
                nodes.append("FREE")
                x,y,_ = f["strings"][k][-1]
                guides.setdefault("FREE",[]).append([i,*_pixel(x,y)])
            if not routes or routes[-1]["nodes"] != nodes:
                routes.append(dict(startFrame=i,nodes=nodes))
        tracks.append(dict(ball=[[*_pixel(*f["balls"][k][:2]),1.] for f in frames],
                           axle=dict(axis=[0.,0.,1.],evidence="沿用原回放",turns=[]),routes=routes,guides=guides,
                           cordLength=round(first.cord_length(k),7)))
    data = dict(sha256="0"*64,fps=clip.fps,division=clip.division,name=clip.name,pixelsPerMeter=PIXELS,
                lengthMode="fixed" if first.unresolved is None else "adaptive",tracks=tracks,
                grips=[[0,0.,0.,0.,0.]],steps=[dict(startFrame=0,title="1",note="1")],
                depth=[dict(frame=0,shoulderYawDeg=0.,rightZ=0.,leftZ=0.,ballZ=[0.]*len(tracks))],
                observations=[dict(frame=i,status="uncertain",lines=[]) for i in range(count)])
    for (k,i),lines in bends.items():
        row = data["observations"][i]
        row.update(status="partial",lines=row["lines"]+[[_pixel(*p) for p in line] for line in lines])
        row["lineHints"] = row.get("lineHints",[])+[dict(cord=k)]*len(lines)
    if DIVISIONS[clip.division]["counterweight"]:
        data["weight"] = [[0.,0.,1.]]*count
        data["depth"][0]["weightZ"] = 0.
    if len(tracks) > 1:
        paths = [[[k for k in path if isinstance(k,str)] for path in f["strings"]] for f in frames]
        data["crossMounts"] = [dict(start=r["startFrame"],end=r["endFrame"],evidence="沿用原回放")
                               for r in cross_mount_runs(paths) if r["cords"]]
    plan = CalibrationPlan(data)
    for k,rope in enumerate(plan.ropes):
        rope.tags = [f.phase[k] if f.phase else "normal" for f in clip.frames]
        rope.wound = np.array([f.wound[k] for f in clip.frames])
        rope.budgets = rope["cordLength"]-rope.wound
    return plan


def correct(clip, view, marks):
    """Move the dragged points, then solve only the frames they reach."""
    count = len(clip.frames)
    spec = DIVISIONS[clip.division]
    frames = [f.model_dump(exclude_none=True) for f in clip.frames]
    keys,bends = {},{}
    for mark in marks:
        index = 0 if mark.target == "CW" else int(mark.target[-1])
        if mark.frame >= count or index >= spec["count"] or (mark.target == "CW" and not spec["counterweight"]):
            raise ValueError("修正点不属于此回放")
        if mark.target.startswith("cord") != (mark.at is not None):
            raise ValueError("只有绳上的点需要弧长比例")
        target = view.world(mark.frame,mark.x,mark.y)
        if np.abs(target).max() > 5:
            raise ValueError("修正点超出场景范围")
        if mark.at is None:
            f = frames[mark.frame]
            old = f["weight"] if mark.target == "CW" else f["balls"][index]
            keys.setdefault(mark.target,{})[mark.frame] = target-old[:2]
        else:
            bends.setdefault((index,mark.frame),[]).append((mark.at,target))
    offsets = {name:spread(rows,count) for name,rows in keys.items()}
    touched = np.zeros(count,bool)
    for rows in offsets.values():
        touched |= np.abs(rows).max(1)>1e-5
    touched[[i for _,i in bends]] = True
    if not touched.any():
        raise ValueError("修正点与原位置相同")
    radius = ball_profile(clip.division)["diameter"]/2000
    posed,lines = [],{}
    for i,old in enumerate(frames):
        f = dict(old,balls=[list(p) for p in old["balls"]])
        for name,rows in offsets.items():
            point = f["balls"][int(name[1])] if name != "CW" else list(f["weight"])
            point[:2] = (np.asarray(point[:2])+rows[i]).round(5).tolist()
            if name == "CW":
                f["weight"] = point
            if i in keys[name]:
                if name == "CW":
                    f["weightConfidence"] = 1.
                elif f.get("confidence"):
                    f["confidence"] = [1. if k==int(name[1]) else q for k,q in enumerate(f["confidence"])]
        f["strings"] = [_route(old,f,k,radius,bends.get((k,i),())) for k in range(len(old["strings"]))]
        for k in range(len(old["strings"])):
            if (k,i) in bends:
                lines[k,i] = [_held(f,k,target) for _,target in bends[k,i]]
        posed.append(f)
    plan = _plan(clip,[dict(f,strings=old["strings"]) for f,old in zip(posed,frames)],lines)
    if len(clip.frames[0].strings) > 1:
        _reject_shared(frames,np.flatnonzero(touched))
    result,sections = clip,[]
    rows = np.flatnonzero(touched)
    for part in np.split(rows,np.flatnonzero(np.diff(rows)>1)+1):
        merged,summary = splice(result,posed,plan,int(part[0]),int(part[-1]))
        sections.append(summary["frames"])
        result = Motion(**clip.model_dump(exclude={"frames"}),frames=merged)
    return result,sections


def _route(old, new, k, radius, bends):
    pins,spans = _open(old,k,radius)
    path = old["strings"][k]
    def end(key,point):
        if isinstance(key,dict):
            return key["joint"]
        return key if isinstance(key,str) else list(point)
    moved = [anchor(new,path[j])-anchor(old,path[j]) if isinstance(path[j],str) else np.zeros(3) for j in pins]
    xyz = np.array([anchor(old,key) for key in path])
    s = arc(xyz)
    result = [end(path[0],xyz[0])]
    for n,points in enumerate(spans):
        d = arc(points)
        u = (d/max(d[-1],1e-9))[:,None]
        points = points+(1-u)*moved[n]+u*moved[n+1]
        lo,hi = s[pins[n]]/s[-1],s[pins[n+1]]/s[-1]
        for at,target in sorted(bends,key=lambda row:row[0]):
            if lo < at <= hi and hi > lo:
                points = _bend(points,(at-lo)/(hi-lo),target)
        result.extend(p.round(7).tolist() for p in points[1:-1])
        result.append(end(path[pins[n+1]],points[-1]))
    return result


def _bend(points, at, target):
    """Pull one place on a free span to the target and ease its neighbours along."""
    d = arc(points)
    u = d/max(d[-1],1e-9)
    grid = np.unique(np.r_[u,at,np.linspace(0,1,9)])
    p = np.stack([np.interp(grid,u,axis) for axis in points.T],axis=1)
    j = int(np.abs(grid-at).argmin())
    weight = np.minimum(grid/max(at,1e-6),(1-grid)/max(1-at,1e-6))
    p[:,:2] += weight[:,None]*(target-p[j,:2])
    return p


def _held(frame, k, target):
    """The short stretch of the bent string that passes through the dragged point."""
    points = np.array([anchor(frame,key) for key in frame["strings"][k]])[:,:2]
    d = arc(points)
    j = int(np.linalg.norm(points-target,axis=1).argmin())
    at = np.unique(np.clip([d[j]-HELD,d[j],d[j]+HELD],0,d[-1]))
    return np.stack([np.interp(at,d,axis) for axis in points.T],axis=1)


def _reject_shared(frames, rows):
    for i in rows:
        a,b = ({tuple(p) for p in path if not isinstance(p,(str,dict))} for path in frames[i]["strings"])
        if a & b:
            raise ValueError(f"第 {i} 帧两根绳相扣，请在标定中修正")
