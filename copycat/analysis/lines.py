"""Find every moving thin line in a picture and tell which of them are string.

A slack string may lie anywhere, so nothing is assumed about its place or
shape. What moves against the scenery and is thin is a candidate. What the
string of this clip looks like is learned from the strands that an earlier
replay already has right.
"""
from typing import NamedTuple

import cv2
import numpy as np

STEPS = 24          # directions of the line filter
HALF = 14           # half length of the line filter, pixels
# A root-brightness change above the noise, and where a pixel has clearly changed.
STILL,CHANGED = .45,.95
WEAK = .24          # weakest contrast of a line, in units of square-root brightness
TURN = .7           # sharpest bend between two short steps of one line, radians
BLURRED = .4        # the picture is shrunk this much to find string smeared by its speed
LOOKS = 31          # exposures the empty scene is put together from


def _bank():
    y,x = np.mgrid[-HALF:HALF+1,-HALF:HALF+1].astype("float32")
    for angle in np.arange(STEPS)*np.pi/STEPS:
        s,n = x*np.cos(angle)+y*np.sin(angle), y*np.cos(angle)-x*np.sin(angle)
        kernel = np.exp(-.5*(2*s/HALF)**2-.5*(n/.9)**2)
        yield angle,kernel/kernel.sum()


BANK = list(_bank())
ANGLES = BANK[::2]


def shift(image, x, y):
    return cv2.warpAffine(image,np.float32([[1,0,x],[0,1,y]]),image.shape[1::-1],
                          flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)


class Line(NamedTuple):
    points: np.ndarray
    strength: float
    blurred: bool
    colour: np.ndarray      # of the line, and its steps from either side
    string: float = 0.      # how much it looks like this clip's string


def scenery(images):
    """The scene without what moves."""
    return np.median(np.stack(images),0).astype("uint8")


def _root(image):
    # Sensor noise grows with the square root of brightness.
    return np.sqrt(image.astype("float32")+8)


def _soft(root):
    return cv2.GaussianBlur(root,(3,3),0)


def respond(root, sides):
    """Contrast and direction of light lines and of dark lines. Between two light strands runs a dark one."""
    grey = root.mean(2)*1.7
    red = (root[...,2]-.5*root[...,0]-.5*root[...,1])*.8
    zero = np.zeros(grey.shape,"float32")
    light,dark = ([zero.copy(),zero.copy()] for _ in range(2))
    for channel in (grey,red):
        for angle,kernel in ANGLES:
            line = cv2.filter2D(channel,cv2.CV_32F,kernel.astype("float32"))
            for side,gain in sides:
                dx,dy = round(-side*np.sin(angle)),round(side*np.cos(angle))
                one,two = shift(line,dx,dy),shift(line,-dx,-dy)
                found = [(light,(line-cv2.max(one,two))*gain)]
                if channel is grey and gain == 1:
                    found.append((dark,cv2.min(one,two)-line))
                for (best,direction),value in found:
                    better = value > best
                    best[better] = value[better]
                    direction[better] = angle
    return light,dark


def _longest(pixels):
    """The longest way through touching pixels by two sweeps, and all pixels of their group."""
    def sweep(start):
        came,queue = {start:None},[start]
        for at in queue:
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    step = at[0]+dx,at[1]+dy
                    if step in pixels and step not in came:
                        came[step] = at
                        queue.append(step)
        way = [queue[-1]]
        while came[way[-1]] is not None:
            way.append(came[way[-1]])
        return way,came
    return sweep(sweep(next(iter(pixels)))[0][0])


def _ways(pixels, least):
    """Every long way through a set of pixels. Crossing strands and closed loops hold several."""
    while len(pixels) >= .6*least:
        way,group = _longest(pixels)
        if len(way) >= least:
            yield np.array(way,float)
            pixels = pixels-{(x+dx,y+dy) for x,y in way for dx in (-1,0,1) for dy in (-1,0,1)}
        else:
            pixels = pixels-group.keys()


def ridges(best, angle, least):
    """Crests of a response as ordered curves with their mean strength."""
    height,width = best.shape
    y,x = np.mgrid[:height,:width].astype("float32")
    nx,ny = -np.sin(angle),np.cos(angle)
    smooth = cv2.GaussianBlur(best,(3,3),.7)
    one = cv2.remap(smooth,x+nx,y+ny,cv2.INTER_LINEAR)
    two = cv2.remap(smooth,x-nx,y-ny,cv2.INTER_LINEAR)
    crest = (smooth > WEAK)&(smooth >= one)&(smooth >= two)
    count,label,stats,_ = cv2.connectedComponentsWithStats(crest.astype("uint8"),connectivity=8)
    for n in range(1,count):
        x0,y0,w,h,size = stats[n]
        if size < .6*least or max(w,h) < least:
            continue
        ys,xs = np.nonzero(label[y0:y0+h,x0:x0+w] == n)
        for way in _ways(set(zip(xs.tolist(),ys.tolist())),least):
            yield from _smooth_parts(way+[x0,y0],best,least)


def _smooth_parts(way, best, least):
    """A way without its steps from pixel to pixel, cut where it bends sharply."""
    way = np.stack([np.convolve(np.pad(axis,2,mode="edge"),np.ones(5)/5,"valid") for axis in way.T],1)
    col,row = way.round().astype(int).T
    strength = float(best[row.clip(0,best.shape[0]-1),col.clip(0,best.shape[1]-1)].mean())
    way = way[::3]
    step = np.diff(way[::2],axis=0)
    heading = np.unwrap(np.arctan2(step[:,1],step[:,0]))
    cuts = [0,*(2*np.flatnonzero(abs(np.diff(heading)) > TURN)+2),len(way)]
    for a,b in zip(cuts,cuts[1:]):
        part = way[a:b]
        if len(part) > 3 and length(part) >= least:
            yield part,strength


def length(points):
    return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())


def _colour(root, points, side):
    along = np.gradient(points,axis=0)
    along /= np.maximum(np.linalg.norm(along,axis=1,keepdims=True),1e-6)
    normal = np.c_[-along[:,1],along[:,0]]
    def look(at):
        x,y = at.astype("float32").T
        return cv2.remap(root,x[:,None],y[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]
    line = look(points)
    steps = [np.median(line-look(points+s*side*normal),0) for s in (1,-1)]
    # Which side is which depends on the order of the points.
    return np.r_[np.median(line,0),*sorted(steps,key=lambda step:-step.sum())]


def find(image, empty, low, high):
    """Moving thin lines inside a window of the picture, sharp ones first."""
    cut = np.s_[low[1]:high[1],low[0]:high[0]]
    root = _root(image[cut])
    change = abs(_soft(root)-_soft(_root(empty[cut]))).max(2)
    moved = np.clip((change-STILL)/(CHANGED-STILL),0,1)
    taken = np.zeros(moved.shape,"uint8")
    found = []
    small = cv2.resize(root,None,fx=BLURRED,fy=BLURRED,interpolation=cv2.INTER_AREA)
    for blurred,picture,sides,side,wide in ((False,root,((4.5,1.),(3.,1.15)),5,5),(True,small,((5.5,1.),),13,15)):
        mask = cv2.resize(cv2.blur(moved,(5,5)),small.shape[1::-1],interpolation=cv2.INTER_AREA) if blurred else moved
        for best,angle in respond(picture,sides):
            for points,strength in list(ridges(best*mask,angle,10 if blurred else 12)):
                points = points/(BLURRED if blurred else 1)
                x,y = points.round().astype(int).T
                if taken[y.clip(0,taken.shape[0]-1),x.clip(0,taken.shape[1]-1)].mean() < .5:
                    found.append(Line(points+low,strength*(.9 if blurred else 1),blurred,_colour(root,points,side)))
            _paint(taken,found,low,wide)
        _paint(taken,found,low,15)
    return found


def _paint(taken, lines, low, wide):
    """One string is one line, however often it shows."""
    for line in lines:
        cv2.polylines(taken,[(line.points-low).round().astype(np.int32)],False,1,wide)


def _features(line):
    look = np.r_[line.colour[:3]/10,line.colour[3:]/5,min(line.strength,3)/2]
    bend = abs(np.diff(line.points[::3],2,axis=0)).mean() if len(line.points) > 8 else 1.
    return np.r_[1,look,np.outer(look,look)[np.triu_indices(len(look))],line.blurred,min(bend,2)]


def learn(string, other):
    """Logistic model of what sets the string of this clip apart from every other line."""
    x = np.array([_features(line) for line in [*string,*other]])
    y = np.r_[np.ones(len(string)),np.zeros(len(other))]
    middle,spread = x.mean(0),x.std(0)+1e-6
    middle[0],spread[0] = 0,1
    z = (x-middle)/spread
    share = np.where(y > 0,.5/max(len(string),1),.5/max(len(other),1))*len(y)
    w = np.zeros(z.shape[1])
    for _ in range(12):
        p = 1/(1+np.exp(-np.clip(z@w,-30,30)))
        curve = p*(1-p)*share+1e-6
        w -= np.linalg.solve((z*curve[:,None]).T@z+2*np.eye(len(w)),z.T@((p-y)*share)+2*w)
    def judge(line):
        return line._replace(string=float(1/(1+np.exp(-np.clip((_features(line)-middle)/spread@w,-30,30)))))
    return judge
