"""Follow the yo-yo and the free counterweight through a clip, in pixels only.

A counterweight is often a faint blur. It has no fixed colour, so a single
frame cannot tell it from a sleeve or a logo. Shortlist everything that moves
against its own recent background, then learn what each object looks like in
this clip, from marked frames when there are any and from the most certain
detections of the colour tracker otherwise.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

norm = np.linalg.norm
WINDOW = 7          # distinct exposures on each side that supply the background
SPAN = 80           # working width of the shoulders, pixels
MARKS = 5           # fewer marks than this also bootstrap from the colour tracker
MISS = -3.
PASSES = 5
# Colour-free prior over FEATURES plus a bias, one row for the ball and one for the weight.
# Fitted by logistic regression to six hand-checked 5A recordings of four
# players. It ranks blobs until the clip's own appearance has been learned.
FEATURES = ("small","large","peaked","surround","hand","nearHand","arm","onArm",
            "head","nearHead","cord","height","far")
PRIOR = np.array([
    [-4.119,14.672,-.45,-.772,-2.417,-1.804,3.225,-.435,-.734,-.809,1.347,.544,-.165,-6.164],
    [-.569,7.97,5.948,-1.562,.311,.506,2.305,.01,1.056,-.633,-.185,-.957,.644,-7.874],
])


@dataclass
class Shortlist:
    """Moving blobs of one exposure, in full-resolution pixels."""
    xy: np.ndarray
    features: np.ndarray
    lab: np.ndarray
    rays: np.ndarray


def _segment(p, a, b):
    d = b-a
    u = np.clip(((p-a)@d)/max(d@d,1e-9),0,1)
    return norm(p-a-u[:,None]*d,axis=1)


def _peaks(response, count, radius=10):
    s = response.copy()
    for _ in range(count):
        y,x = divmod(int(s.argmax()),s.shape[1])
        if s[y,x] <= .01:
            return
        cv2.circle(s,(x,y),radius,0,-1)
        yield x,y


def shortlist(image, neighbours, k, points, span):
    """Blobs that differ from the median of nearby exposures, small and large."""
    def blur(m, r):
        return cv2.GaussianBlur(m,(0,0),r)

    image = image.astype("float32")
    background = np.median(neighbours,0).astype("float32")
    # Sensor noise grows with the square root of brightness. Dividing by it
    # keeps a grey blur on a dark stage as visible as a cup on a white wall.
    change = abs(image-background)/np.sqrt(np.minimum(image,background)+10)/4
    m = np.clip(change.max(2),0,1)
    fine,g2,g4,g7,g12 = (blur(m,r) for r in (.9,2.5,4,7.5,12))
    small,large = g2-.7*g7, g4-.7*g12
    ridge = np.clip(fine-g2,0,None)*8
    found = []
    for response,count in ((small,12),(large,10)):
        for x,y in _peaks(response,count):
            if all((x-a)**2+(y-b)**2 > 36 for a,b in found):
                found.append((x,y))
    if not found:
        return Shortlist(np.zeros((0,2)),np.zeros((0,len(FEATURES))),np.zeros((0,3)),np.zeros((0,3)))
    at = np.array(found)
    x,y = at.T
    q = at/k
    hands = points[[100,121]]
    shoulders,elbows,wrists = points[[5,6]],points[[7,8]],points[[91,112]]
    hand = norm(q[:,None]-hands,axis=2).min(1)/span
    arm = np.min([_segment(q,elbows[i],end[i]) for end in (wrists,shoulders) for i in (0,1)],axis=0)/span
    head = norm(q-points[0],axis=1)/span
    h,w = m.shape
    u = np.linspace(.15,.85,24)[:,None,None]
    rays = []
    for grip in hands*k:
        line = (at*(1-u)+grip*u).astype(int)
        rays.append(np.clip(ridge[line[...,1].clip(0,h-1),line[...,0].clip(0,w-1)],0,1).mean(0))
    center = shoulders.mean(0)
    weight = blur(m,2.2)[...,None]+1e-3
    colour = (blur(image*m[...,None],2.2)/weight)[y,x]
    lab = cv2.cvtColor((colour[None]/255).clip(0,1).astype("float32"),cv2.COLOR_BGR2LAB)[0]
    features = np.c_[small[y,x],large[y,x],g2[y,x]-g4[y,x],g12[y,x],np.minimum(hand,1),hand<.25,
                     np.minimum(arm,.6),arm<.12,np.minimum(head,1),head<.4,np.max(rays,0),
                     np.clip((q[:,1]-center[1])/span,-3,4)/3,
                     np.maximum(0,norm(q-center,axis=1)/span-2.5)]
    return Shortlist(q,features,lab,np.zeros((len(q),3)))


class Collector:
    """Shortlist each exposure once its later neighbours have been decoded."""
    def __init__(self, rays):
        self.rays = rays
        self.k = None
        self.window = deque(maxlen=2*WINDOW+1)
        self.first = 0
        self.rows = []

    def add(self, image, previous, points, span):
        if self.k is None:
            self.k = min(1.,SPAN/span)
        if len(self.window) == self.window.maxlen:
            self.first += 1
        small = cv2.resize(image,None,fx=self.k,fy=self.k,interpolation=cv2.INTER_AREA)
        self.window.append((small,image,previous,points,span))
        if self.first+len(self.window)-len(self.rows) > WINDOW:
            self._emit()

    def _emit(self):
        i = len(self.rows)-self.first
        near = [row[0] for j,row in enumerate(self.window) if 2 <= abs(j-i) <= WINDOW]
        small,image,previous,points,span = self.window[i]
        blobs = shortlist(small,near or [small],self.k,points,span)
        if len(blobs.xy):
            blobs.rays = self.rays(image,previous,points,span,blobs.xy)
        self.rows.append(blobs)

    def finish(self):
        while len(self.rows) < self.first+len(self.window):
            self._emit()
        return self.rows


def _logistic(x, y, w, ridge=1.):
    mean,sd = x.mean(0),x.std(0)+1e-6
    z = np.c_[(x-mean)/sd,np.ones(len(x))]
    penalty = ridge*np.r_[np.ones(z.shape[1]-1),.01]
    b = np.zeros(z.shape[1])
    for _ in range(15):
        p = 1/(1+np.exp(-(z@b).clip(-20,20)))
        hessian = (z*(w*p*(1-p))[:,None]).T@z+np.diag(penalty)
        b -= np.clip(np.linalg.solve(hessian,z.T@(w*(p-y))+penalty*b),-3,3)
    scale = b[:-1]/sd
    return scale,b[-1]-scale@mean


def _decode(scores, rows, spans):
    """Best joint path. Each object is on one blob or missing, never both on one."""
    total = None
    back = []
    for t,row in enumerate(rows):
        q = row.xy
        gain = scores[0][t][:,None]+scores[1][t][None]
        if len(q):
            gain[:-1,:-1][norm(q[:,None]-q[None],axis=2)<.13*spans[t]] -= 20
        if t:
            cost = np.zeros((len(last)+1,len(q)+1))
            if len(last) and len(q):
                cost[:-1,:-1] = np.minimum(4.,norm(last[:,None]-q[None],axis=2)/spans[t])
            cost[-1,:-1] = cost[:-1,-1] = 1.
            # The two moves are independent, so maximise over one at a time.
            trial = total[:,:,None]-cost[None]
            weight = trial.argmax(1)
            trial = trial.max(1)[:,None,:]-cost[:,:,None]
            ball = trial.argmax(0)
            gain += trial.max(0)
            back.append((ball,weight))
        total,last = gain,q
    a,b = np.unravel_index(total.argmax(),total.shape)
    path = [(a,b)]
    for ball,weight in reversed(back):
        a = ball[a,b]
        b = weight[a,b]
        path.append((a,b))
    return np.array(path[::-1])


def _smooth(rows, spans, chosen, value, pinned):
    """Reward blobs near a parabola through the certain positions around them."""
    xy = np.array([row.xy[c] if c<len(row.xy) else [0.,0.] for row,c in zip(rows,chosen)])
    good = np.flatnonzero([c<len(row.xy) and v[c]>1 for row,c,v in zip(rows,chosen,value)])
    for t,row in enumerate(rows):
        near = good[(abs(good-t)<=5)&(good!=t)]
        if t in pinned or not len(row.xy) or len(near)<4 or near[0]>t or near[-1]<t:
            continue
        dt = near-t
        basis = np.c_[np.ones(len(dt)),dt,dt**2]
        w = np.exp(-abs(dt)/2)[:,None]
        at = np.linalg.solve((basis*w).T@basis+np.diag([1e-6,.02,.3]),(basis*w).T@xy[near])[0]
        yield t,2*(1-np.minimum(norm(row.xy-at,axis=1)/spans[t]/.25,2))


def follow(rows, spans, marks, guesses):
    """Return (positions, scores, rays) of the ball and the counterweight.

    marks: per object {exposure: xy}, positions a person has confirmed.
    guesses: per object (xy, score) from the colour tracker.
    A missing object keeps a zero score and an undefined position.
    """
    owner = np.concatenate([np.full(len(r.xy),t) for t,r in enumerate(rows)])
    offset = np.cumsum([0]+[len(r.xy) for r in rows])
    if not len(owner):
        return [(np.full((len(rows),2),np.nan),np.zeros(len(rows)),np.zeros((len(rows),3))) for _ in marks]
    features = np.concatenate([r.features for r in rows])
    lab = np.concatenate([r.lab for r in rows])/[30,15,15]
    prior = [np.clip(features@row[:-1]+row[-1],-6,2) for row in PRIOR]
    pins,known = [],[]
    for confirmed,(xy,score) in zip(marks,guesses,strict=True):
        pin,examples = {},[]

        def nearest(t, p):
            d = norm(rows[t].xy-p,axis=1)
            return int(d.argmin()) if len(d) and d.min()<.15*spans[t] else None

        for t,p in confirmed.items():
            pin[t] = nearest(t,p)
            if pin[t] is not None:
                examples.append((t,pin[t]))
        if max(map(len,marks)) < MARKS:
            order = np.flatnonzero(score>.7)
            order = order[np.argsort(-score[order])][:max(12,len(rows)//3)]
            examples += [(t,j) for t in order if t not in confirmed and (j:=nearest(t,xy[t])) is not None]
        pins.append(pin)
        known.append(examples)
    path = plain = None
    for step in range(PASSES):
        scores = []
        for k,examples in enumerate(known):
            value = prior[k]
            if len(examples)>=3:
                # Appearance in this clip: colour, size, height and the prior.
                z = np.c_[lab,lab**2,features[:,:5]*[4,4,8,4,1],norm(lab[:,1:],axis=1)*15/60,prior[k]]
                y = np.zeros(len(z))
                y[[offset[t]+j for t,j in examples]] = 1
                use = np.isin(owner,[t for t,_ in examples])
                scale,bias = _logistic(z[use],y[use],np.where(y[use]>0,1.,1/8))
                value = np.clip(z@scale+bias,-6,4)
            scores.append([np.r_[value[a:b],MISS] for a,b in zip(offset,offset[1:])])
        plain,previous = [[row.copy() for row in rows_] for rows_ in scores],plain
        if step:
            for k in range(2):
                for t,bonus in list(_smooth(rows,spans,path[:,k],previous[k],pins[k])):
                    scores[k][t][:-1] += bonus
        final = [[row.copy() for row in rows_] for rows_ in scores]
        for k,pin in enumerate(pins):
            for t,j in pin.items():
                scores[k][t][:] -= 50
                scores[k][t][-1 if j is None else j] += 100
        path = _decode(scores,rows,spans)
        known = [[(t,c) for t,c in enumerate(path[:,k]) if c<len(rows[t].xy) and (plain[k][t][c]>1 or pins[k].get(t)==c)]
                 for k in range(2)]
    result = []
    for k in range(2):
        xy,score,rays = np.full((len(rows),2),np.nan),np.zeros(len(rows)),np.zeros((len(rows),3))
        for t,c in enumerate(path[:,k]):
            if c<len(rows[t].xy):
                xy[t] = rows[t].xy[c]
                score[t] = 1/(1+np.exp(-final[k][t][c]))
                rays[t] = rows[t].rays[c]
        for t,p in marks[k].items():
            xy[t],score[t] = p,1.
        result.append((xy,score,rays))
    return result
