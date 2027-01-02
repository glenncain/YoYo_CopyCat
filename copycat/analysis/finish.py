"""The standard last stage for a 5A clip: trace, correct, compare, and say what to check.

Every step adds a solved version of the clip. A step that cannot be solved is left
out, and the version whose string the picture supports best over the whole clip wins,
so the result is never worse supported than the replay it started from.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import numpy as np

from copycat.analysis.analyze import analyze
from copycat.analysis.calibration import lookup
from copycat.analysis.project import sources, write_project
from copycat.analysis.refine import choose_project, read_lines, refine_project, support
from copycat.analysis.trace import take_back, trace_project
from copycat.motion import FrameError, Motion, MotionFile, motion_json

DOUBT = .6      # lower support is worth a look: about half of such exposures are off
JOIN = 3        # doubtful exposures this close together are one moment
ROOM = (1,3,6) # exposures around a blocked one that lose their traced lines, attempt by attempt
KINDS = dict(timing=False,fingers=True)


@dataclass
class Version:
    name: str
    folder: Path
    clip: Motion


def _solve(file, folder, division, hypothesis, cache):
    """A solved version is saved next to its project, a failed one returns the error."""
    try:
        clip = analyze(file,division,calibration=folder,hypothesis=hypothesis,cache=cache)
    except ValueError as error:
        return None,error
    raw = motion_json(clip)
    folder.with_suffix(".json").write_text(raw,encoding="utf8")
    return MotionFile.model_validate_json(raw).expanded,None


def doubts(worth, fps):
    """Moments in which the picture supports the string poorly, the worst first."""
    low = np.flatnonzero(worth < DOUBT)
    runs = np.split(low,np.flatnonzero(np.diff(low) > JOIN)+1) if len(low) else []
    rows = [dict(frames=[int(run[0]),int(run[-1])],seconds=[round(float(run[0]/fps),2),round(float(run[-1]/fps),2)],
                 support=round(float(worth[run].min()),2)) for run in runs]
    return sorted(rows,key=lambda row:row["support"])


def finish(file, folder, division, base, output, *, hypothesis=None, cache=None, say=lambda text:None):
    """Write the best supported project, its replay and the report into a new folder."""
    if division != "5A":
        raise ValueError("finish 只用于 5A，其他组别用 trace 描线")
    steps = output/"steps"
    steps.mkdir(parents=True)
    versions,left_out = [Version("given",folder,base)],{}

    def solve(made):
        errors = {}
        for name,files in made.items():
            shutil.rmtree(steps/name,ignore_errors=True)
            write_project(steps/name,files)
        with ProcessPoolExecutor(2) as pool:
            jobs = {name:pool.submit(_solve,file,steps/name,division,hypothesis,cache) for name in made}
            for name,job in jobs.items():
                clip,error = job.result()
                if clip is None:
                    left_out[name],errors[name] = str(error),error
                else:
                    left_out.pop(name,None)
                    versions.append(Version(name,steps/name,clip))
        return errors

    say("描线并求解")
    files,_ = trace_project(file,folder,division,base,hypothesis=hypothesis,redraw=True)
    untraced = set()
    for room in (*ROOM,None):
        error = solve(dict(traced=files)).get("traced")
        if room is None or not isinstance(error,FrameError):
            break
        # A traced line can leave a finger or an arm no room. There the marks from before have to do.
        untraced |= {i+k for i in error.reasons for k in range(-room,room+1) if 0 <= i+k < len(base.frames)}
        files = take_back(files,sources(folder),untraced)
        say("放回受阻帧的原标线并重新求解")
    main = versions[-1]
    spec = lookup(file,division,main.folder,hypothesis=hypothesis)
    scale,balls = spec["pixelsPerMeter"],[np.asarray(p[:2],float) for p in spec.ropes[0]["ball"]]
    lines = read_lines(file,[f.model_dump() for f in main.clip.frames],spec)

    say("修正搭脱和手指并求解")
    made = {}
    for name,fingers in KINDS.items():
        try:
            files,counts = refine_project(file,main.folder,division,main.clip,hypothesis=hypothesis,
                                          fingers=fingers,lines=lines)
        except ValueError as error:
            left_out[name] = str(error)
            continue
        if counts["retimed"] or counts["otherFingers"]:
            made[name] = files
    if made:
        solve(made)
    rivals = [main]+[v for v in versions if v.name in KINDS]
    if len(rivals) > 1:
        say("逐帧比较并求解")
        files,counts = choose_project(file,[v.folder for v in rivals],division,[v.clip for v in rivals],
                                      hypothesis=hypothesis,lines=lines)
        if sum(n > 0 for n in counts["frames"]) > 1:
            solve(dict(mixed=files))
    worth = {v.name:support([f.model_dump() for f in v.clip.frames],balls,lines,scale) for v in versions}
    best = max(versions,key=lambda v:worth[v.name].mean())
    shutil.copytree(best.folder,output/"project")
    (output/"motion.json").write_text(motion_json(best.clip),encoding="utf8")
    report = dict(version=best.name,support={name:round(float(each.mean()),3) for name,each in worth.items()},
                  leftOut=left_out,untraced=sorted(untraced),doubts=doubts(worth[best.name],best.clip.fps))
    (output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=1),encoding="utf8")
    return report
