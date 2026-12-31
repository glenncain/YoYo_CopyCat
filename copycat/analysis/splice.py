"""Replace one section of a solved clip without disturbing the rest."""
import numpy as np

from copycat.analysis.calibration import solve_range
from copycat.motion import DIVISIONS, contact_id, reference
from copycat.physics.armcord import swept_contacts
from copycat.physics.cord import anchor, arc

# Solved context on either side. The seam goes where it meets the old result best.
CONTEXT = 12
SAMPLES = 40


def _cord(frame, index):
    points = np.array([anchor(frame,k) for k in frame["strings"][index]])
    s = arc(points)
    return np.stack([np.interp(np.linspace(0,s[-1],SAMPLES),s,axis) for axis in points.T],axis=1)


def deviation(a, b):
    """Largest distance between corresponding points of two solutions of one exposure (mm)."""
    gaps = [np.linalg.norm(_cord(a,k)-_cord(b,k),axis=1).max() for k in range(len(a["strings"]))]
    gaps += [np.linalg.norm(np.subtract(a[k],b[k]),axis=1).max() for k in ("body","L","R","balls")]
    return 1000*float(max(gaps))


def _contacts(frame):
    """Visits in material order. Layers are only resolved with the surface."""
    ids = [[contact_id(k) for k in path if reference(k)] for path in frame["strings"]]
    return [[key[:2] if isinstance(key,tuple) else key for key in row] for row in ids]


def changed(old, new):
    """Whether the tracks or contacts of an exposure differ from the earlier solution."""
    return _contacts(old) != _contacts(new) or any(
        np.abs(np.subtract(old[k],new[k]))[...,:2].max() > 1e-4
        for k in ("balls","weight") if new.get(k) is not None)


def splice(clip, posed, plan, lo, hi):
    base = [f.model_dump(exclude_none=True) for f in clip.frames]
    count = len(posed)
    if clip.division != plan["division"] or len(base) != count or abs(clip.fps-plan["fps"]) > 1e-6:
        raise ValueError("原回放与标定的组别、帧数或帧率不同，请全片求解")
    if DIVISIONS[clip.division]["lengthSolver"]:
        adaptive = plan["lengthMode"] == "adaptive"
        if adaptive != (clip.frames[0].unresolved is not None) or any(
                abs(clip.frames[0].cord_length(k)-rope["cordLength"]) > .001
                for k,rope in enumerate(plan.ropes)):
            raise ValueError("原回放的绳长或绳长模式与标定不同，请全片求解")
    first,last = max(0,lo-CONTEXT),min(count-1,hi+CONTEXT)
    solved = dict(enumerate(solve_range(posed,plan,first,last),first))

    def seam(rows):
        """The outermost replaced frame, and how far the old result lies from it."""
        gaps = {i:deviation(base[i],solved[i]) for i in rows}
        best = min(gaps.values())
        # Prefer the smallest section among equally good seams.
        i = next(i for i in rows if gaps[i] <= best+.5)
        return i,round(gaps[i],2)

    start,left = (0,0.) if first == 0 else seam(range(lo,first-1,-1))
    stop,right = (count-1,0.) if last == count-1 else seam(range(hi,last+1))
    merged = [solved[i] if start<=i<=stop else base[i] for i in range(count)]
    joints = [i for i in (start-1,stop) if 0<=i<count-1]
    crossing = {i for k in range(len(plan.ropes))
                for i in swept_contacts(merged,joints,clip.division,index=k)} if joints else set()
    outside = [i for i in range(count) if not start<=i<=stop]
    return merged,dict(frames=[start,stop],seamMm=[left,right],seamCrossings=sorted(crossing),
                       staleFrames=[i for i in outside if changed(base[i],posed[i])])
