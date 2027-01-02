"""The standard last stage for a 5A clip: trace, correct, compare, and say what to check.

Every step adds a solved version of the clip. A step that cannot be solved is left
out, and the version whose string the picture supports best over the whole clip wins,
so the result is never worse supported than the replay it started from.

Three rules of real string follow. The yo-yo and the counterweight go where the string
pulls them, so a route that explains their motion and the picture better wins. String
that reaches a hand in two places goes round the hand, and string hangs loose only for
a reason. Lines cannot tell a loop that is not there, so these steps may cost a little
support.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import shutil

import numpy as np

from copycat.analysis.analyze import analyze, redo
from copycat.analysis.around import around_project
from copycat.analysis.calibration import lookup
from copycat.analysis.earn import tauten_project
from copycat.analysis.guess import guess_project
from copycat.analysis.project import sources, write_project
from copycat.analysis.refine import choose_project, read_lines, refine_project, support
from copycat.analysis.splice import CONTEXT
from copycat.analysis.trace import take_back, trace_project
from copycat.motion import FrameError, Motion, MotionFile, motion_json

DOUBT = .6      # lower support is worth a look: about half of such exposures are off
JOIN = 3        # doubtful exposures this close together are one moment
ROOM = (1,3,6) # exposures around a blocked one that lose their traced lines, attempt by attempt
LOSS = .1      # support that a rule of real string may cost where it changes the string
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


def _resolve(file, folder, division, hypothesis, cache, base, span):
    """Solve one section of a clip again. Returns its frames and the first one's place, or the error."""
    try:
        clip,summary = redo(file,division,base,f"{span[0]}:{span[-1]}",calibration=folder,hypothesis=hypothesis,cache=cache)
    except ValueError as error:
        return None,error
    if summary["seamCrossings"]:
        return None,ValueError("接缝处绳穿过手或身体")
    first,last = summary["frames"]
    return ([f.model_dump() for f in clip.frames[first:last+1]],first),None


def sections(changed):
    """Changed exposures as tuples. Those that share solved context stay together."""
    cuts = np.flatnonzero(np.diff(changed) > 2*CONTEXT+1)+1
    return [tuple(map(int,part)) for part in np.split(np.array(changed,int),cuts) if len(part)]


def obey(make, before, file, folder, division, clip, weigh, *, hypothesis=None, cache=None):
    """Apply one rule of real string section by section. Returns the new clip and its exposures, or none.

    `make` writes the project without the exposures it is given and returns those it changed. A section that
    cannot be solved gives up the exposures in the way, then all of them. `weigh` reads the support of some
    frames from their first place on, and `before` holds that of the clip.
    """
    without,known,tries = set(),{},0
    while changed := make(without):
        keys = sections(changed)
        fresh = [key for key in keys if key not in known]
        with ProcessPoolExecutor(2) as pool:
            jobs = [pool.submit(_resolve,file,folder,division,hypothesis,cache,clip,key) for key in fresh]
            known |= {key:job.result() for key,job in zip(fresh,jobs)}
        bad = False
        for key in keys:
            part,error = known[key]
            if part:
                lost = before[list(key)]-weigh(*part)[np.array(key)-part[1]]
                if lost.mean() <= LOSS:
                    continue
                # The picture speaks against the rule at these exposures only.
                near = {i for i,loss in zip(key,lost) if loss > LOSS}
            else:
                # What is in the way may lie next to the exposure that fails, and may be longer than a moment.
                reasons = getattr(error,"reasons",None) or key
                far = {i:min(abs(i-j) for j in reasons) for i in key}
                room = max(1<<tries,min(far.values()))
                near = {i for i in key if far[i] <= room}
            without |= near
            bad = True
        if not bad:
            frames = [f.model_dump() for f in clip.frames]
            for key in keys:
                part,first = known[key][0]
                frames[first:first+len(part)] = part
            return Motion.model_validate(clip.model_dump()|dict(frames=frames)),changed
        tries += 1
    return None,[]


def moments(frames, fps):
    """Runs of exposures with their times."""
    runs = np.split(np.array(frames,int),np.flatnonzero(np.diff(frames) > 1)+1) if frames else []
    return [dict(frames=[int(run[0]),int(run[-1])],seconds=[round(float(run[0]/fps),2),round(float(run[-1]/fps),2)])
            for run in runs]


def doubts(worth, fps):
    """Moments in which the picture supports the string poorly, the worst first."""
    low = np.flatnonzero(worth < DOUBT)
    runs = np.split(low,np.flatnonzero(np.diff(low) > JOIN)+1) if len(low) else []
    rows = [dict(frames=[int(run[0]),int(run[-1])],seconds=[round(float(run[0]/fps),2),round(float(run[-1]/fps),2)],
                 support=round(float(worth[run].min()),2)) for run in runs]
    return sorted(rows,key=lambda row:row["support"])


def natural(file, best, division, steps, lines, weigh, *, hypothesis=None, cache=None, say=lambda text:None):
    """Apply the rules of real string one after another. Returns the versions they made and what each rule changed."""
    versions,found = [],[]

    def around(*args, **kwargs):
        files,found[:] = around_project(*args,**kwargs)
        return files,sorted({i for wrap in found for i in range(wrap.first,wrap.last+1)})

    changed = {}
    for name,rule,text in (("routes",partial(guess_project,cache=cache),"按画面和受力比较其他绳路并求解"),
                           ("around",around,"查找绕手的绳并求解"),
                           ("taut",tauten_project,"拉直没有理由松弛的绳并求解")):
        say(text)

        def make(without):
            files,frames = rule(file,best.folder,division,best.clip,hypothesis=hypothesis,lines=lines,without=without)
            shutil.rmtree(steps/name,ignore_errors=True)
            write_project(steps/name,files)
            return frames

        before = weigh([f.model_dump() for f in best.clip.frames])
        clip,changed[name] = obey(make,before,file,steps/name,division,best.clip,weigh,hypothesis=hypothesis,cache=cache)
        if clip:
            best = Version(name,steps/name,clip)
            versions.append(best)
            (steps/f"{name}.json").write_text(motion_json(clip),encoding="utf8")
    return versions,changed|dict(around=found)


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
    def weigh(frames, first=0):
        part = slice(first,first+len(frames))
        return support(frames,balls[part],lines[part],scale)

    def worth(version):
        return weigh([f.model_dump() for f in version.clip.frames])

    best = max(versions,key=lambda v:worth(v).mean())
    later,changed = natural(file,best,division,steps,lines,weigh,hypothesis=hypothesis,cache=cache,say=say)
    if later:
        versions += later
        best = later[-1]
    worths = {v.name:worth(v) for v in versions}
    shutil.copytree(best.folder,output/"project")
    (output/"motion.json").write_text(motion_json(best.clip),encoding="utf8")
    fps = best.clip.fps
    report = dict(version=best.name,support={name:round(float(each.mean()),3) for name,each in worths.items()},
                  leftOut=left_out,untraced=sorted(untraced),
                  around=[dict(frames=[wrap.first,wrap.last],seconds=[round(wrap.first/fps,2),round(wrap.last/fps,2)],
                               between=[wrap.enter,wrap.leave],side=wrap.side) for wrap in changed["around"]],
                  routes=moments(changed["routes"],fps),straightened=changed["taut"],doubts=doubts(worths[best.name],fps))
    (output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=1),encoding="utf8")
    return report
