"""Trace the visible string in the picture, starting from a solved replay.

The replay says which strands to expect and roughly where. The picture then
decides: a strand is followed as a thin line that differs from both sides,
is not part of the scenery, has this clip's string colour and moves smoothly
between exposures. Whatever fails one of these stays untraced.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from itertools import islice
import json

import cv2
import numpy as np

from copycat.analysis.calibration import lookup
from copycat.analysis.lines import BANK, HALF, length, shift
from copycat.analysis.project import resolve, sources, visit_ids
from copycat.analysis.rope import SHOWN, even, follow_video, names
from copycat.analysis.sampling import frame_range, open_video
from copycat.analysis.taut import NODES, steady
from copycat.checks.linecheck import distances, path_pins, project_points
from copycat.physics.cord import anchor

SIDE = 4.5          # where the surroundings of a line are measured
STEP = 4            # spacing of the samples along a strand
REACH = 36          # how far the string may lie from the solved strand
KEEP = .3           # weakest line contrast, in units of square-root brightness
LEAST = 30          # shortest traced piece
CORNER = .4         # sharpest turn within three samples, radians
WOBBLE = 2.         # farthest distance from a smooth curve, pixels
PAD = 48
SCENERY = 12        # exposures between two looks at the scenery
LOOKS = 8           # looks compared with one exposure
APART = 14          # exposures the performer needs to clear the scenery
DEEP = 18           # steps per unit of contrast in a stored look: the full range fits in a byte
STEP_COLOUR = 1.    # least step from the surroundings, in the string's own colour
ALIKE = .93         # least cosine to that colour
JUMP = 14           # farthest a strand's error moves between nearby exposures, pixels
LONG = 120          # a piece this long needs no neighbour to confirm it
MISS = .035         # farthest a piece may point past the supports of its strand, metres
# How near the forearm it runs, how loose it is and how much longer than the forearm,
# metres: such a doubled strand is skin.
LIMB,LOOSE,FOLD = .06,.25,.08
TURN = .1           # a strand round an arm has to pass this near the arm mark, metres
SAME = 4            # a piece this close to a drawn line adds nothing, pixels
ROUGH = 10          # a drawn line this close to a traced one shows the same string, pixels
PREFIX = "auto-"    # names of traced lines in an observation table


@dataclass
class Piece:
    cord: int
    key: tuple
    points: np.ndarray
    colour: np.ndarray
    strength: float
    offset: np.ndarray      # position of its middle relative to the solved strand
    miss: float             # how far it points past the supports of the strand, metres


@dataclass
class Course:
    """A whole strand from one support to the next, as the string was followed."""
    points: np.ndarray
    span: int
    seen: bool              # the picture shows it, otherwise it follows from weight and momentum
    cord: int = 0
    supports: np.ndarray | None = None  # both ends, also where something hides the string next to them


def respond(image):
    """Contrast and direction of the best thin line through every pixel."""
    # Sensor noise grows with the square root of brightness.
    root = np.sqrt(image.astype("float32")+8)
    best = np.zeros(image.shape[:2],"float32")
    angle = np.zeros(image.shape[:2],"float32")
    for a,kernel in BANK:
        line = cv2.filter2D(root,cv2.CV_32F,kernel)
        dx,dy = round(-SIDE*np.sin(a)),round(SIDE*np.cos(a))
        one,two = shift(line,dx,dy),shift(line,-dx,-dy)
        value = np.maximum((line-np.maximum(one,two)).max(2),(np.minimum(one,two)-line).max(2))
        better = value > best
        best[better] = value[better]
        angle[better] = a
    return best,angle


def _route(best, angle, strand, taken):
    """The strongest smooth curve that runs along one expected strand."""
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(strand,axis=0),axis=1))]
    count = max(8,int(s[-1]/STEP))
    u = np.linspace(0,s[-1],count)
    base = np.stack([np.interp(u,s,axis) for axis in strand.T],1)
    smooth = cv2.GaussianBlur(base,(1,9),2,borderType=cv2.BORDER_REPLICATE)
    along = np.gradient(smooth,axis=0)
    along /= np.maximum(np.linalg.norm(along,axis=1,keepdims=True),1e-6)
    normal = np.c_[-along[:,1],along[:,0]]
    offsets = np.arange(-REACH,REACH+1.)
    points = base[:,None]+offsets[None,:,None]*normal[:,None]
    x,y = np.moveaxis(points.round().astype(int),2,0)
    height,width = best.shape
    inside = (x>=0)&(x<width)&(y>=0)&(y<height)
    y,x = y.clip(0,height-1),x.clip(0,width-1)
    turn = np.arctan2(along[:,1],along[:,0])[:,None]
    gain = np.minimum(best[y,x],1.6)*np.clip(np.cos(2*(angle[y,x]-turn)),0,1)*inside*~taken[y,x]
    cost = .003*abs(offsets)
    total,back = gain[0]-cost,[]
    for row in gain[1:]:
        padded = np.pad(total,3,constant_values=-1e3)
        moves = np.stack([padded[3-j:len(padded)-3-j]-.1*abs(j) for j in range(-3,4)])
        pick = moves.argmax(0)
        back.append(np.arange(len(offsets))-(pick-3))
        total = moves.max(0)+row-cost
    k = [int(total.argmax())]
    for row in back[::-1]:
        k.append(int(row[k[-1]]))
    k = np.array(k[::-1])
    rows = np.arange(count)
    return points[rows,k],gain[rows,k]


def _smooth(run):
    """The longest smooth part of a run, as a cubic. Prints and folds wobble."""
    first,last = 0,len(run)
    while last-first >= 5:
        part = run[first:last]
        u = np.linspace(-1,1,len(part))
        curve = np.stack([np.polyval(np.polyfit(u,axis,min(3,len(part)//4)),u) for axis in part.T],1)
        miss = np.linalg.norm(curve-part,axis=1)
        if miss.max() <= WOBBLE:
            return curve
        # A route that changes over to another line does so near one end.
        if miss[:len(part)//2].max() > miss[len(part)//2:].max():
            first += 1
        else:
            last -= 1
    return None


def _pieces(points, gain):
    """Smooth stretches with a line under them. The route may jump between two lines."""
    good = np.flatnonzero(gain>KEEP)
    if not len(good):
        return
    step = np.zeros_like(points)
    step[3:-3] = points[6:]-points[:-6]
    heading = np.unwrap(np.arctan2(step[:,1],step[:,0]))
    corner = np.zeros(len(points),bool)
    corner[6:-6] = abs(heading[9:-3]-heading[3:-9]) > CORNER
    good = good[~corner[good]]
    for part in np.split(good,np.flatnonzero(np.diff(good)>3)+1):
        if len(part) < 5:
            continue
        cut = slice(part[0],part[-1]+1)
        run = points[cut]
        if len(part) < .7*len(run) or length(run) < LEAST:
            continue
        curve = _smooth(run)
        if curve is not None and length(curve) >= LEAST:
            yield curve,float(np.median(gain[cut]))


def _colour(root, points):
    """Median colour step from the surroundings to the line."""
    along = np.gradient(points,axis=0)
    along /= np.maximum(np.linalg.norm(along,axis=1,keepdims=True),1e-6)
    normal = np.c_[-along[:,1],along[:,0]]
    def look(at):
        x,y = at.astype("float32").T
        return cv2.remap(root,x[:,None],y[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]
    line = look(points)
    return np.r_[np.median(line,0),np.median(line-(look(points+SIDE*normal)+look(points-SIDE*normal))/2,0)]


def expected(frame, cord, ball, scale):
    """Projected strands between successive supports, named by their order."""
    path = frame["strings"][cord]
    xy = project_points(np.array([anchor(frame,key) for key in path]),frame["balls"][cord],ball,scale)
    pins,names = zip(*path_pins(path).items())
    for n,(a,b) in enumerate(zip(pins,pins[1:])):
        if np.linalg.norm(np.diff(xy[a:b+1],axis=0),axis=1).sum() >= LEAST:
            yield (names[n],names[n+1],names[:n+1].count(names[n])),xy[a:b+1]


def _miss(points, strand):
    """A straight continuation of the piece should reach both supports of its strand.

    Otherwise the replay holds the string elsewhere, and the line would only bend it.
    """
    n = max(3,len(points)//3)
    miss = []
    for support,end,back in ((strand[0],points[0],points[n]),(strand[-1],points[-1],points[-n-1])):
        x,y = (end-back)/np.linalg.norm(end-back)
        dx,dy = support-end
        miss.append(abs(x*dy-y*dx))
    return max(miss)


def trace_frame(image, frame, balls, scale, looks):
    """Candidate pieces of every cord in one exposure. `looks` show the scenery at other times."""
    strands = [(cord,key,xy) for cord in range(len(frame["strings"]))
               for key,xy in expected(frame,cord,balls[cord],scale)]
    if not strands:
        return []
    everything = np.vstack([xy for *_,xy in strands])
    low = np.maximum(everything.min(0)-PAD,0).astype(int)
    high = np.minimum(everything.max(0)+PAD,image.shape[1::-1]).astype(int)
    if (high-low).min() < 2*HALF:
        return []
    cut = np.s_[low[1]:high[1],low[0]:high[0]]
    best,angle = respond(image[cut])
    if looks:
        best = np.clip(best-np.median([look[cut] for look in looks],0)/DEEP,0,None)
    taken = np.zeros(best.shape,"uint8")
    # Skin folds and the outline of a hand are thin lines too.
    for side in "LR":
        hand = project_points(np.array(frame[side],float),frame["balls"][0],balls[0],scale)-low
        cv2.fillConvexPoly(taken,cv2.convexHull(hand.round().astype(np.int32)),1)
    taken = cv2.dilate(taken,np.ones((13,13),"uint8"))
    for ball in balls[:len(frame["balls"])]:
        cv2.circle(taken,tuple(np.round(ball-low).astype(int).tolist()),round(.04*scale),1,-1)
    root = np.sqrt(image[cut].astype("float32")+8)
    found = []
    for cord,key,xy in strands:
        points,gain = _route(best,angle,xy-low,taken.astype(bool))
        for run,strength in _pieces(points,gain):
            middle = run[len(run)//2]
            near = (xy-low)[np.linalg.norm(xy-low-middle,axis=1).argmin()]
            found.append(Piece(cord,key,run+low,_colour(root,run),strength,middle-near,
                               _miss(run,xy-low)/scale))
            # Strands side by side are different lines.
            cv2.polylines(taken,[run.round().astype(np.int32)],False,1,5)
    return found


def select(found):
    """Keep pieces in the string's colour whose place agrees with nearby exposures.

    `found` maps an exposure to its pieces. The clearest pieces of each cord
    show what colour the string adds to whatever is behind it.
    """
    kept = {}
    for cord in {p.cord for pieces in found.values() for p in pieces}:
        mine = [p for pieces in found.values() for p in pieces if p.cord == cord]
        mine.sort(key=lambda p:-length(p.points)*p.strength)
        clear = np.array([p.colour[3:] for p in mine[:max(5,len(mine)//5)]])
        string = np.median(clear,0)
        string /= max(np.linalg.norm(string),1e-9)
        for i,pieces in found.items():
            kept.setdefault(i,[]).extend(
                p for p in pieces if p.cord == cord and p.colour[3:]@string >= STEP_COLOUR*np.sqrt(3)
                and p.colour[3:]@string >= ALIKE*np.linalg.norm(p.colour[3:]))
    def confirmed(i, p):
        if length(p.points) >= LONG:
            return True
        near = [q for j in (i-2,i-1,i+1,i+2) for q in kept.get(j,()) if (q.cord,q.key) == (p.cord,p.key)]
        return any(np.linalg.norm(q.offset-p.offset) <= JUMP for q in near)
    return {i:[p for p in pieces if p.miss <= MISS and confirmed(i,p)] for i,pieces in kept.items()}


def _look(image):
    lines = cv2.dilate(respond(image)[0],np.ones((5,5),"uint8"))
    return np.round(lines*DEEP).astype("uint8")


def trace_video(file, frames, spec, lo, hi):
    """Traced pieces for exposures lo to hi of a clip with a solved replay."""
    def nearby(i):
        far = [j for j in looks if abs(j-i) >= APART]
        return [looks[j] for j in sorted(far,key=lambda j:abs(j-i))[:LOOKS]]

    def one(item):
        i,image = item
        balls = [np.asarray(rope["ball"][i][:2],float) for rope in spec.ropes]
        return i,trace_frame(image,frames[i],balls,spec["pixelsPerMeter"],nearby(i))

    def spread(job, items):
        # A few images at a time: a long clip does not fit in memory.
        while batch := list(islice(items,8)):
            yield from pool.map(job,batch)

    with ThreadPoolExecutor(4) as pool:
        with open_video(file) as (_,images):
            looks = {i*SCENERY:look for i,look in enumerate(spread(_look,islice(images,0,None,SCENERY)))}
        with open_video(file) as (_,images):
            found = dict(spread(one,islice(enumerate(images),lo,hi+1)))
    return select(found)


def _shown(points):
    """The longest stretch inside the picture."""
    inside = np.flatnonzero(((points >= 0)&(points <= 1280)).all(1))
    return points[max(np.split(inside,np.flatnonzero(np.diff(inside) > 1)+1),key=len)]


def wrapped(routes, wraps, guides):
    """Strands of every exposure that turn round a part of the body, counted from the counterweight."""
    over = []
    for route in routes:
        ahead = np.cumsum([node not in wraps and node not in guides for node in route])
        over.append({int(k)-1 for node,k in zip(route,ahead) if node in wraps})
    return over


def doubled(points, joints, scale):
    """How much longer than a forearm a strand is that seems to run along it and back, metres. Otherwise none.

    The shine and the outline of the skin look like that.
    """
    link = np.diff(points,axis=0)
    size,middle = np.linalg.norm(link,axis=1),(points[1:]+points[:-1])/2
    if size.sum() < np.linalg.norm(points[-1]-points[0])+LOOSE*scale:
        return 0.
    most = 0.
    for elbow,wrist in ((7,9),(8,10)):
        bone = joints[wrist]-joints[elbow]
        reach = max(np.linalg.norm(bone),1e-9)
        beside = distances(middle,[joints[[elbow,wrist]]]) < LIMB*scale
        u = (middle-joints[elbow])@bone/reach**2
        # A loop that hangs in front of the arm from elsewhere does not turn back at the elbow.
        turn = np.linalg.norm(middle-(points[0]+points[-1])/2,axis=1).argmax()
        if u[turn] < min(u[0],u[-1]):
            most = max(most,(size[beside&(u > 0)&(u < 1)].sum()-reach)/scale)
    return most


def skin(folds):
    """Exposures with a clearly doubled strand, and those next to them where it is still doubled at all."""
    marked = {i for i,most in folds.items() if most > FOLD}
    for step in (1,-1):
        for i in sorted(marked,reverse=step < 0):
            while folds.get(i+step,0) > 0:
                i += step
                marked.add(i)
    return marked


def courses(story, frames, balls, scale, over):
    """Strands of a followed string, where its supports agree with the replay.

    The string is followed in the picture and knows no arms. `over` lists the
    strands that turn round one on the way. They have to pass where the replay lays them.
    """
    def seen(i, points):
        return project_points(np.array(points,float),frames[i]["balls"][0],np.array(balls[i][:2]),scale)

    def kept(i, guess):
        path = frames[i]["strings"][0]
        pins,way = list(path_pins(path)),seen(i,[anchor(frames[i],key) for key in path])
        return [j for j,strand in enumerate(guess.strands)
                if (j not in over[i] or distances(way[pins[j]:pins[j+1]+1],[strand.points]).max() <= TURN*scale)
                and not (i in bare and folds[i][j] > 0)]

    folds = {i:[doubled(s.points,seen(i,frames[i]["body"]),scale) for s in guess.strands] for i,guess in story.items()}
    bare = skin({i:max(row) for i,row in folds.items()})
    found = {}
    for i,guess in story.items():
        same = names(guess.supports) == tuple(path_pins(frames[i]["strings"][0]).values())
        found[i] = [Course(p := _shown(s.points if s.shown is None else s.shown),j,s.seen >= SHOWN and length(p) >= LEAST,
                           supports=s.points[[0,-1]])
                    for j in (kept(i,guess) if same else []) for s in (guess.strands[j],)]
    return found


def straighten(found, visits, over, scale):
    """Redraw every visible strand through time. Strands round an arm keep the shape that was seen."""
    strands = {}
    for i,row in found.items():
        for course in row:
            if course.seen and course.span not in over[i]:
                strands.setdefault(tuple(visits[i][course.span:course.span+2]),{})[i] = course
    for strand in strands.values():
        calm = steady({i:course.points for i,course in strand.items()},scale,
                      {i:course.supports for i,course in strand.items()})
        for i,points in calm.items():
            # A support can lie outside the picture, and marks cannot.
            strand[i].points = points if ((points >= 0)&(points <= 1280)).all() else _shown(even(points,NODES))


def trace_project(file, folder, division, base, *, hypothesis=None, frames=None, redraw=False):
    """Trace the string along an earlier replay. Returns a new set of project layers and the counts."""
    spec = lookup(file,division,folder,hypothesis=hypothesis)
    if base.division != division or len(base.frames) != len(spec.axes):
        raise ValueError("描线用的回放与标定的组别或帧数不一致")
    lo,hi = frame_range(frames,len(spec.axes))
    files,whole = sources(folder),{}
    solved = [f.model_dump() for f in base.frames]
    if division == "5A":
        data,_ = resolve(files,hypothesis)
        whole = dict(visits=visit_ids(data["tracks"][0]["routes"],len(solved)),case=spec.provenance["hypothesis"])
        strands = [len(list(path_pins(f["strings"][0]))) for f in solved]
        if strands != [len(ids) for ids in whole["visits"]]:
            raise ValueError("描线用的回放与标定的绳路不同，先用这份标定求解")
        over = wrapped(spec.ropes[0].routes,spec.ropes[0]["bodyWraps"],spec.ropes[0]["guides"])
        found = courses(follow_video(file,solved,spec,lo,hi),solved,spec.ropes[0]["ball"],spec["pixelsPerMeter"],over)
        straighten(found,whole["visits"],over,spec["pixelsPerMeter"])
    else:
        found = trace_video(file,solved,spec,lo,hi)
    files,summary = add_lines(files,found,redraw=redraw,**whole)
    resolve(files,hypothesis)
    return files,summary


def take_back(files, earlier, frames):
    """Put the lines of these exposures back as they were in the earlier layers of the same project."""
    table,source,rules = (json.loads(files[k]) for k in ("observations","hypotheses","constraints"))
    before,cases,named = (json.loads(earlier[k]) for k in ("observations","hypotheses","constraints"))
    for i in frames:
        table["observations"][i] = before["observations"][i]

    def merge(now, then, key):
        rows = [row for row in now.get(key,[]) if row["frame"] not in frames]
        rows += [row for row in then.get(key,[]) if row["frame"] in frames]
        if rows or key in now:
            now[key] = sorted(rows,key=lambda row:row["frame"])

    merge(rules,named,"lines")
    for name,each in source["cases"].items():
        merge(each,cases["cases"][name],"assignments")
    return _packed(files,table,source,rules)


def _packed(files, table, source, rules):
    """The layers with changed marks, and the fingerprint that ties them together."""
    def pack(data):
        return json.dumps(data,ensure_ascii=False,indent=1).encode()
    raw = pack(table)
    source["observationsSha256"] = hashlib.sha256(raw).hexdigest()
    return dict(files,observations=raw,hypotheses=pack(source),constraints=pack(rules))


def _simple(points):
    return cv2.approxPolyDP(points.astype("float32"),.7,False)[:,0].round(1).tolist()


def _covered(line, lines):
    a = np.asarray(line,float)
    dense = np.concatenate([p+(q-p)*np.linspace(0,1,12)[:,None] for p,q in zip(a,a[1:])])
    return np.percentile(distances(dense,lines),80) <= ROUGH


def _replaced(line, strands):
    """Whether a followed strand shows the string that a drawn line stands for."""
    a = np.asarray(line,float)
    inside = [s for s in strands if len(s.points) > 1]
    return bool(inside) and min(inside,key=lambda s:distances(a,[s.points]).mean()).seen


def add_lines(files, found, *, redraw=False, visits=None, case=None):
    """Write traced pieces into the layers of a calibration project.

    Drawn lines stay. Complete exposures, exposures without visible string and
    paired sections were judged by eye, so they are left alone as well. Lines
    from an earlier run are replaced. With `redraw`, a drawn line that no rule
    names gives way to traced lines along the same string, and whole strands
    also enter exposures that were judged to show no string. They are bound to their supports: `visits` lists the support ids of each exposure in `case`.
    """
    table,source,rules = (json.loads(files[k]) for k in ("observations","hypotheses","constraints"))
    def stale(row):
        return row["frame"] in found and row["line"].startswith(PREFIX)
    if "lines" in rules:
        rules["lines"] = [rule for rule in rules["lines"] if not stale(rule)]
    for each in source["cases"].values():
        if "assignments" in each:
            each["assignments"] = [row for row in each["assignments"] if not stale(row)]
    named = {(rule["frame"],rule["line"]) for rule in rules.get("lines",[])}
    named |= {(rule["frame"],rule["line"]) for each in source["cases"].values()
              for rule in each.get("assignments",[])}
    # A whole string is followed from what shows before and after. It finds string the eye passed over.
    judged = ("visible",) if visits and redraw else ("visible","not_visible")
    lines = frames = redrawn = 0
    for row in table["observations"]:
        i = row["frame"]
        if (i not in found or row["status"] in judged
                or any(a <= i <= b for a,b in rules.get("paired",[]))):
            continue
        drawn = {name:line for name,line in row["lines"].items() if not name.startswith(PREFIX)}
        if redraw and found[i]:
            traced = [p.points for p in found[i]]
            rough = [name for name,line in drawn.items() if (i,name) not in named
                     and (_replaced(line,found[i]) if visits else _covered(line,traced))]
            drawn = {name:line for name,line in drawn.items() if name not in rough}
            redrawn += len(rough)
        if visits:
            fresh = [p for p in found[i] if p.seen]
        else:
            fresh = [p for p in found[i]
                     if not drawn or np.median(distances(p.points,list(drawn.values()))) > SAME]
        row["lines"] = drawn | {f"{PREFIX}{n}":_simple(p.points) for n,p in enumerate(fresh)}
        if fresh:
            row["status"] = "partial"
        elif not drawn and row["status"] == "partial":
            row["status"] = "uncertain"
        lines += len(fresh)
        frames += bool(fresh)
        if visits:
            source["cases"][case].setdefault("assignments",[]).extend(
                dict(cord=p.cord,frame=i,line=f"{PREFIX}{n}",between=visits[i][p.span:p.span+2],whole=True,
                     evidence="自动描线，沿整绳追踪得到") for n,p in enumerate(fresh))
        elif len(source["tracks"]) > 1:
            for each in source["cases"].values():
                each.setdefault("assignments",[]).extend(
                    dict(cord=p.cord,frame=i,line=f"{PREFIX}{n}",evidence="自动描线，沿已解出的该绳附近找到")
                    for n,p in enumerate(fresh))
    return _packed(files,table,source,rules),dict(lines=lines,frames=frames,redrawn=redrawn)
