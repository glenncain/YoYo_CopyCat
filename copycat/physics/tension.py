"""Pull free strands taut unless the picture or an obstacle bends them.

The surface solve leaves spare material as sag in whichever span is free. A
string under tension runs straight between its tangents, so slack needs a
reason: a traced stroke, an authored guide, or something in the way.
"""
from typing import NamedTuple

import numpy as np

from copycat.analysis.calibration_spec import route_pins
from copycat.checks.linecheck import distances, path_pins, project_points, samples
from copycat.checks.straight import MIN_RUN_PX, STROKE_PX
from copycat.motion import ball_profile, material_pins, reference
from copycat.physics.armcord import body_gaps, hand_shell_gaps
from copycat.physics.collision import ball_radius
from copycat.physics.cord import anchor, arc
from copycat.physics.length import path_length
from copycat.physics.fingers import DISPLAY, finger_distances, incident_edges
from copycat.physics.drape import drape, resample
from copycat.physics.dynamics import digits
from copycat.physics.forces import GRAVITY, RIM, SLACK, read_forces
from copycat.physics.surface import RADII

# A straightened strand may miss the traced one by a hand-drawn stroke's error.
STROKE = 4.
# A straight stroke is no evidence of a bow. An offset this large only means
# that the finger or axle behind it is slightly misplaced. In metres.
OFFSET = .025
# A strand that pulls with this share of the weight of the yo-yo is straight,
# whatever shape was traced. The offset above is all that a trace may add.
LOADED = .5
# Sweep a strand in small steps so that it cannot jump over a finger or an arm.
STEP = .01
STEPS = 24
MARGIN = 1e-6
SKIN = .00025
PULLS = 80
LEVERAGE = .01
# A deliberate turn is matched to the nearest point of the fitted cord.
TURN = .02
# Bends enter and leave over this many exposures.
EASE = 2


class Obstacles:
    """Everything one cord can rest on. Tightening may not worsen any clearance."""
    def __init__(self, frame, index, division):
        self.path = frame["strings"][index]
        self.body = np.asarray(frame["body"])
        self.bones = digits(frame)
        self.hands = {side:np.asarray(frame[side]) for side in "LR"}
        self.tie = {"L10":2,"R10":7}.get(self.path[0])
        self.balls = np.asarray(frame["balls"])
        self.radius = ball_radius(division)
        self.active = None

    def near(self, xyz, a, b):
        """Keep only what the flight could reach while it straightens."""
        self.active = None
        part = xyz[a:b+1]
        chord = part[-1]-part[0]
        u = np.clip((part-part[0])@chord/max(chord@chord,1e-12),0,1)
        reach = np.linalg.norm(part-part[0]-u[:,None]*chord,axis=1).max()+STEP
        gaps = [rows[0].min(1) for rows in self.contacts(xyz,a,b)]
        self.active = gaps[0]<reach,gaps[1].min()<reach,[side for side,gap in zip("LR",gaps[2:4]) if gap.min()<reach]

    def contacts(self, xyz, a, b):
        """Gap, position along each segment and outward normal, for every obstacle."""
        part = xyz[a:b+1]
        edge = np.diff(part,axis=0)
        size = np.maximum((edge*edge).sum(1),1e-15)
        bones,body,sides = self.active or (slice(None),True,"LR")
        tie = self.tie if a==0 else None
        gap,delta,near = finger_distances(part,self.bones,RADII,tie)
        gap,delta,near = gap[bones],delta[bones],near[bones]
        along = ((near-part[:-1])*edge).sum(2)/size
        normal = delta/np.maximum(np.linalg.norm(delta,axis=2,keepdims=True),1e-12)
        rows = [(gap,along,normal)]
        if body:
            rows.append(body_gaps(self.body,part))
        for side in sides:
            gap,along,normal = hand_shell_gaps(side,self.hands[side],part)
            if a == 0 and self.path[0] == side+"10":
                # The cord starts inside its tie joint.
                gap[incident_edges(part,0,DISPLAY[2])] = 1.
            rows.append((gap[None],along[None],normal[None]))
        for ball in self.balls:
            # A strand that visits this axle belongs inside its groove.
            if min(np.linalg.norm(part[[0,-1]]-ball,axis=1)) < self.radius:
                continue
            u = np.clip(((ball-part[:-1])*edge).sum(1)/size,0,1)
            away = part[:-1]+u[:,None]*edge-ball
            d = np.linalg.norm(away,axis=1)
            rows.append(((d-self.radius)[None],u[None],(away/np.maximum(d,1e-12)[:,None])[None]))
        return rows

    def gaps(self, xyz, a, b):
        return np.concatenate([rows[0].min(1) for rows in self.contacts(xyz,a,b)])


def settle(p, a, b, obstacles):
    """Repeat until nothing cuts into an obstacle any more."""
    for _ in range(PULLS):
        if not clear(p,a,b,obstacles):
            break


def clear(p, a, b, obstacles):
    """Push every link out of what it cuts into. Tell whether any did."""
    moved = False
    for gap,along,normal in obstacles.contacts(p,a,b):
        row,col = np.nonzero(gap < SKIN)
        for r,c in zip(row,col):
            u = along[r,c]
            shares = np.array([1-u if c else 0.,u if a+c+1 < b else 0.])
            size = shares@shares
            # Next to a fixed end a link has no leverage to get out of the way.
            if size > LEVERAGE:
                p[a+c:a+c+2] += shares[:,None]*normal[r,c]*(SKIN-gap[r,c])/size
                moved = moved or gap[r,c] < 0
    return moved


def pull(xyz, a, b, obstacles):
    """Shorten one flight like a string under tension that slides on its obstacles."""
    p = xyz.copy()
    rest = np.maximum(np.linalg.norm(np.diff(p[a:b+1],axis=0),axis=1),1e-6)
    weight = (rest[1:]/(rest[1:]+rest[:-1]))[:,None]
    # Swing towards the straight line until something is in the way.
    s = np.r_[0,np.cumsum(rest)]/rest.sum()
    bend = xyz[a:b+1]-xyz[a]-s[:,None]*(xyz[b]-xyz[a])
    count = min(STEPS,int(np.ceil(np.linalg.norm(bend,axis=1).max()/STEP))+1)
    for share in np.linspace(0,1,count+1)[1:]:
        trial = xyz.copy()
        trial[a:b+1] -= share*bend
        if obstacles.gaps(trial,a,b).min(initial=1.) < SKIN:
            break
        p = trial
    else:
        return p
    for _ in range(PULLS):
        old = p[a:b+1].copy()
        for part in (slice(0,None,2),slice(1,None,2)):
            goal = weight*p[a:b-1]+(1-weight)*p[a+2:b+1]
            p[a+1:b][part] = goal[part]
        move = p[a:b+1]-old
        p[a:b+1] = old+move*np.minimum(1,STEP/2/np.maximum(np.linalg.norm(move,axis=1),1e-12))[:,None]
        clear(p,a,b,obstacles)
        if np.linalg.norm(p[a:b+1]-old,axis=1).max() < 2e-5:
            break
    # The tension and the contacts balance slightly inside the obstacle.
    settle(p,a,b,obstacles)
    return p


def straight(stroke):
    size = np.linalg.norm(stroke[-1]-stroke[0])
    return size >= MIN_RUN_PX and distances(stroke,[stroke[[0,-1]]]).max() <= STROKE_PX


class Picture:
    """The traced strokes and authored guides that a tightened cord must still fit."""
    def __init__(self, plan, i, frame):
        self.strokes,self.slack,self.pulled,self.extra = [],[],[],None
        if plan is None:
            return
        index = plan.index
        path = frame["strings"][index]
        self.place = frame["balls"][index],np.asarray(plan["ball"][i][:2]),plan["pixelsPerMeter"]
        marks = plan["observations"][i]
        visible = marks["status"] == "visible"
        spans = [None]*len(marks["lines"])
        route = plan.routes[i]
        if marks.get("lineHints") and [route[j] for j in route_pins(route)] == list(path_pins(path).values()):
            pins = list(path_pins(path))
            spans = [(pins[h["span"]],pins[h["span"]+1]) if "span" in h else None for h in marks["lineHints"]]
        self.strokes = [(samples(line),span) for line,span in zip(marks["lines"],spans,strict=True)]
        self.slack = [max(STROKE,OFFSET*self.place[2]) if straight(line) else STROKE for line,_ in self.strokes]
        for name in route:
            if name in plan["guides"]:
                t,x,y = np.asarray([row[:3] for row in plan["guides"][name]],float).T
                self.strokes.append((np.array([[np.interp(i,t,x),np.interp(i,t,y)]]),None))
                self.slack.append(STROKE)
        if visible:
            self.slack = [min(limit,marks["limit"]) for limit in [*self.slack,STROKE]]
            self.extra = marks["lines"],marks["masks"]
        self.pulled = self.slack if visible else [max(limit,OFFSET*self.place[2]) for limit in self.slack]

    def errors(self, xyz):
        if not self.strokes:
            return []
        xy = project_points(xyz,*self.place)
        rows = [distances(line,[xy[slice(span[0],span[1]+1) if span else slice(None)]])
                for line,span in self.strokes]
        if self.extra:
            points = samples(xy)
            for x,y,radius in self.extra[1]:
                points = points[np.linalg.norm(points-[x,y],axis=1)>radius]
            rows.append(distances(points,self.extra[0]).max(initial=0,keepdims=True))
        return rows


def supports(frame, index, division, xyz, turns):
    """The runs between supports, cut at the deliberate turns."""
    path = frame["strings"][index]
    pins = material_pins(path)
    for a,b in zip(pins,pins[1:]):
        # A cord leaving and reaching the same axle is an open loop, not a taut run.
        if isinstance(path[a],str) and path[a] == path[b]:
            continue
        cuts = {a,b}
        for turn in turns:
            distance = np.linalg.norm(xyz[a:b+1]-turn,axis=1)
            if distance.min() < TURN:
                cuts.add(a+int(distance.argmin()))
        cuts = sorted(cuts)
        for k,(c,d) in enumerate(zip(cuts,cuts[1:])):
            if d-c > 1:
                yield (reference(path[a]),reference(path[b]),pins.index(a),k),c,d


def enter(frame, path, before, xyz, a, b, guard):
    """Turn the groove points about a visited axle to face the straightened run.

    Their radius and side clearance come from the groove, so keep both.
    Returns the part of the run that lies outside the grooves.
    """
    ends = [a,b]
    for side,step in ((0,1),(1,-1)):
        key = path[ends[side]]
        if not (isinstance(key,str) and key[0] == "Y"):
            continue
        ball,axis = (np.asarray(frame[name][int(key[1:])],float) for name in ("balls","axes"))
        rim = ends[side]+step
        while a < rim < b and np.linalg.norm(xyz[rim]-ball) < guard:
            rim += step
        if not a < rim < b:
            continue
        axis = axis/np.linalg.norm(axis)
        goal = xyz[rim]-ball
        goal = goal-(goal@axis)*axis
        for j in range(ends[side]+step,rim,step):
            v = before[j]-ball
            along = v@axis
            xyz[j] = ball+along*axis+np.linalg.norm(v-along*axis)*goal/np.linalg.norm(goal)
        ends[side] = rim-step
    return ends


def shares(xyz, a, b, move, obstacles, picture, limits):
    """Which parts of a change neither the picture nor an obstacle forbids."""
    size = np.linalg.norm(move,axis=1).max()
    before = np.minimum(obstacles.gaps(xyz,a,b),0)-MARGIN
    allowed = [0.]
    for share in np.linspace(0,1,min(STEPS,int(np.ceil(size/STEP))+EASE)+1)[1:]:
        trial = xyz.copy()
        trial[a:b+1] += share*move
        if (obstacles.gaps(trial,a,b) >= before).all() and all(
                (row <= limit).all() for row,limit in zip(picture.errors(trial),limits)):
            allowed.append(share)
    return allowed


def flights(frame, index, division, picture, turns=(), loaded=()):
    """Each free run with its taut shape and the shares of that change which are allowed.

    `loaded` are the strands, counted from the start of the cord, that the motion shows under tension.
    """
    path = frame["strings"][index]
    xyz = np.array([anchor(frame,key) for key in path],float)
    obstacles = Obstacles(frame,index,division)
    guard = ball_radius(division)+RIM
    errors = picture.errors(xyz)
    fitted = [np.maximum(row,limit)+1e-6 for row,limit in zip(errors,picture.slack)]
    pulled = [np.maximum(row,limit)+1e-6 for row,limit in zip(errors,picture.pulled)]
    for key,a,b in supports(frame,index,division,xyz,turns):
        obstacles.near(xyz,a,b)
        taut = pull(xyz,a,b,obstacles)
        first,last = enter(frame,path,xyz,taut,a,b,guard)
        if (first,last) != (a,b):
            taut = pull(taut,first,last,obstacles)
        move = taut[a:b+1]-xyz[a:b+1]
        size = np.linalg.norm(move,axis=1).max()
        if size < 1e-4:
            continue
        yield key,Flight(a,b,move,size,shares(xyz,a,b,move,obstacles,picture,pulled if key[2] in loaded else fitted))


class Flight(NamedTuple):
    first: int
    last: int
    move: np.ndarray
    size: float
    allowed: list


def tighten(frames, index, division, turns, plan=None, budgets=None):
    """Straighten what is under tension and let go of what is not."""
    skip = plan.traced.keys() | plan.returns.keys() | plan.transfers if plan else ()
    forces = read_forces(frames,index,division)
    heavy = -LOADED*GRAVITY[1]*ball_profile(division)["massGrams"]/1000
    loaded = [{k for k,pull in enumerate(each.pull) if pull is not None and pull > heavy} for each in forces]
    rows = [{} if i in skip else dict(flights(f,index,division,Picture(plan,i,f),turns[i],loaded[i]))
            for i,f in enumerate(frames)]
    for i,(frame,row) in enumerate(zip(frames,rows)):
        path = frame["strings"][index]
        for key,flight in row.items():
            # A real bend nearby in time lets go gradually.
            slack = max((other.size*(1-other.allowed[-1])*(1-abs(i-j)/EASE)
                         for j in range(max(0,i-EASE+1),min(len(rows),i+EASE)) if (other := rows[j].get(key))),
                        default=0.)
            share = max(s for s in flight.allowed if s <= max(0.,1-slack/flight.size)+1e-9)
            # Going round an obstacle can take more string than there is.
            shift_within(frame,path,flight.first,flight.last,share*flight.move,None if budgets is None else budgets[i])
    release(frames,index,division,turns,plan,forces,skip,budgets)


def shift(path, a, b, move):
    for j in range(a+1,b):
        path[j] = (np.asarray(path[j])+move[j-a]).round(7).tolist()


def shift_within(frame, path, a, b, move, budget):
    """Shift a run unless that takes more string than there is."""
    before = path.copy()
    shift(path,a,b,move)
    if budget is not None and path_length(frame,path) > max(budget,path_length(frame,before)):
        path[:] = before


def release(frames, index, division, turns, plan, forces, skip, budgets):
    """Replace the straight runs that carry no load with a falling strand."""
    guard = ball_radius(division)+RIM
    limit = -SLACK*GRAVITY[1]*ball_profile(division)["massGrams"]/1000
    strands = []
    for i,frame in enumerate(frames):
        path = frame["strings"][index]
        xyz = np.array([anchor(frame,key) for key in path],float)
        row = {}
        for key,a,b in supports(frame,index,division,xyz,turns[i]):
            # The groove holds its part of the cord, slack or not.
            for end,step in ((a,1),(b,-1)):
                if isinstance(path[end],str) and path[end][0] == "Y":
                    ball = np.asarray(frame["balls"][int(path[end][1:])])
                    while a < b-2 and np.linalg.norm(xyz[end+step]-ball) < guard:
                        end += step
                        a,b = (end,b) if step > 0 else (a,end)
            pull = forces[i].pull[key[2]]
            if b-a > 2:
                row[key] = a,b,xyz,pull is not None and pull < limit
        strands.append(row)
    for key in dict.fromkeys(key for row in strands for key in row):
        i = 1
        while i < len(frames):
            start = i
            while i < len(frames) and key in strands[i] and strands[i][key][3]:
                i += 1
            if i > start and key in strands[start-1]:
                fall(frames,index,division,plan,strands,key,start-1,i,skip,budgets)
            i += 1


def fall(frames, index, division, plan, strands, key, start, stop, skip, budgets):
    """One strand from its last loaded exposure until something pulls on it again."""
    rows = [strands[i][key] for i in range(start,stop)]
    shapes = [xyz[a:b+1] for a,b,xyz,_ in rows]
    taut = np.array([arc(shape)[-1] for shape in shapes])
    after = strands[stop].get(key) if stop < len(frames) else None
    final = arc(after[2][after[0]:after[1]+1])[-1] if after else taut[0]
    times = [frames[i]["t"] for i in range(start,stop)]
    share = np.arange(len(rows))/len(rows)
    material = np.maximum(taut,(1-share)*taut[0]+share*final)
    bow = shapes[0][len(shapes[0])//2]-shapes[0][[0,-1]].mean(0)
    size = np.linalg.norm(bow)
    for i,shape,(a,b,xyz,_) in zip(range(start+1,stop),
                                   drape(shapes,times,material,bow/size if size > 1e-6 else [0.,-1.,0.]),rows[1:]):
        if i in skip:
            continue
        s = arc(xyz[a:b+1])
        loose = xyz.copy()
        loose[a+1:b] = resample(shape,s/s[-1])[1:-1]
        obstacles = Obstacles(frames[i],index,division)
        settle(loose,a,b,obstacles)
        move = loose[a:b+1]-xyz[a:b+1]
        picture = Picture(plan,i,frames[i])
        limits = [np.maximum(row,limit)+1e-6 for row,limit in zip(picture.errors(xyz),picture.slack)]
        move *= shares(xyz,a,b,move,obstacles,picture,limits)[-1]
        shift_within(frames[i],frames[i]["strings"][index],a,b,move,None if budgets is None else budgets[i])
