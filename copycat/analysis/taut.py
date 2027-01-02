"""Draw followed strands the way string really runs: straight, or as a calm loop.

A loaded string is straight between the points where it is held. A followed strand
carries pixel noise and hooks towards supports that sit a little off the real
contact, and copied point by point it ripples and shakes from frame to frame.
So every strand becomes one straight line with a short turn at each end, averaged
over neighbouring exposures. Only strands that clearly leave a straight line for
several exposures stay loops. Those lose their ripples but are not averaged, as a
whip changes too much from one exposure to the next.
"""
import numpy as np

from copycat.analysis.lines import length
from copycat.analysis.rope import even

NODES,WAVES = 49,12             # samples of a strand, and sine waves that describe a loop
END,CORE = .03,.04              # string next to a support that does not count for the line, and for its largest gap, metres
LOOP = .04                      # a strand this far off its line hangs loose, metres
HIDDEN = .03                    # a line that stops short of a support but passes this close runs on to it, metres
LONGER,SPARE = 1.25,.06         # or one this much longer than the line, as a factor plus metres
NEAR = 2                        # exposures to either side that vote on loose or straight
TURN,FULL = .004,.01            # end offsets ignored, and kept in full, metres
CALM = 2                        # exposures to either side in the average of a straight strand
ALIKE = .025                    # but only those whose ends agree this well, metres
PLACE = np.linspace(0,1,NODES)
SINES = np.sin(np.pi*np.arange(1,WAVES+1)[:,None]*PLACE)


def line(points, scale):
    """Centre and direction of the straight line that most of a strand follows."""
    size = length(points)
    inner = (PLACE*size > END*scale)&(PLACE*size < size-END*scale)
    points = points[inner] if inner.sum() > 8 else points
    weight = np.ones(len(points))
    for _ in range(12):
        centre = weight@points/weight.sum()
        way = np.linalg.svd((points-centre)*np.sqrt(weight)[:,None],full_matrices=False)[2][0]
        weight = 1/np.maximum(abs((points-centre)@[-way[1],way[0]])/scale,.003)
    return centre,way


def _read(points, supports, scale):
    """A strand as its ends, the offsets of its line at both, its waves, and whether it looks loose."""
    points = even(np.asarray(points,float),NODES)
    centre,way = line(points,scale)
    ends = points[[0,-1]]
    way = way if way@(ends[1]-ends[0]) >= 0 else -way
    feet = centre+((ends-centre)@way)[:,None]*way
    size,span = length(points),(feet[1]-feet[0])@way
    core = (PLACE*size > CORE*scale)&(PLACE*size < size-CORE*scale)
    gap = abs((points-centre)@[-way[1],way[0]])[core].max(initial=0)/scale
    waves = 2*SINES@(points-_chord(ends))/NODES
    tied,offsets = ends.copy(),feet-ends
    for k,support in enumerate(supports):
        # What hides the rest of a straight string does not bend it.
        beside = abs((support-centre)@[-way[1],way[0]])
        if np.linalg.norm(support-ends[k]) > END*scale and beside < HIDDEN*scale:
            tied[k],offsets[k] = support,0
    return dict(ends=ends,tied=tied,offsets=offsets,waves=waves,
                loose=gap > LOOP or size > LONGER*span+SPARE*scale)


def _chord(ends):
    return ends[0]+(ends[1]-ends[0])*PLACE[:,None]


def _offsets(rows, i, scale):
    """End offsets averaged over exposures on both sides, as far as the strand is straight and held alike in both."""
    own = rows[i]["offsets"]
    total,weight = (CALM+1)*own,CALM+1
    for step in range(1,CALM+1):
        if any(j not in rows or rows[j]["loose"] or abs(rows[j]["offsets"]-own).max() > ALIKE*scale
               for j in (i-step,i+step)):
            break
        total = total+(CALM+1-step)*(rows[i-step]["offsets"]+rows[i+step]["offsets"])
        weight += 2*(CALM+1-step)
    return total/weight


def steady(strands, scale, supports):
    """One strand through time, from exposure to points, redrawn without ripples between its two supports."""
    rows = {i:_read(points,np.asarray(supports[i],float),scale) for i,points in strands.items()}
    votes = {i:[rows[j]["loose"] for j in range(i-NEAR,i+NEAR+1) if j in rows] for i in rows}
    for i,vote in votes.items():
        rows[i]["loose"] = 2*sum(vote) > len(vote)
    drawn = {}
    for i,row in rows.items():
        if row["loose"]:
            drawn[i] = (_chord(row["ends"])+SINES.T@row["waves"])[::2]
            continue
        ends = row["tied"]
        offsets = _offsets(rows,i,scale)
        size = np.linalg.norm(offsets,axis=1)[:,None]/scale
        offsets = offsets*np.clip((size-TURN)/(FULL-TURN),0,1)
        feet = ends+offsets
        way = feet[1]-feet[0]
        # The turn is as long as it is deep, so it stays inside the hand.
        inward = np.minimum(np.linalg.norm(offsets,axis=1)/max(np.linalg.norm(way),1e-9),.25)
        turns = [feet[k]+sign*inward[k]*way for k,sign in ((0,1),(1,-1)) if inward[k] > 0]
        drawn[i] = np.array([ends[0],*turns,ends[1]])
    return drawn
