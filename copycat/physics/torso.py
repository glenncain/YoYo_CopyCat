"""Separating planes for cords and articulated arms around the chest shell."""
import numpy as np
from copycat.motion import CORD_RADIUS, RIG


def chest_planes():
    # Support the entire elliptical lathe by tangent planes at each slope.
    # Their intersection also covers the shallow recess at the waist.
    profile = np.array(RIG["chestProfile"])
    dr,dy = np.diff(profile,axis=0).T
    count = RIG["chestPlaneCount"]
    angles = np.arange(count)*(2*np.pi/count)
    x,z = np.cos(angles),np.sin(angles)/RIG["chestScaleZ"]
    slopes = dr[dy>0]/dy[dy>0]
    normals = np.stack(np.broadcast_arrays(x,-slopes[:,None],z),axis=-1).reshape(-1,3)
    normals = np.vstack([normals,[0,1,0],[0,-1,0]])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    radial = np.hypot(normals[:,0],normals[:,2]*RIG["chestScaleZ"])
    offsets = (np.c_[radial,normals[:,1]]@profile.T).max(1)
    return normals,offsets


NORMALS,OFFSETS = chest_planes()


def girth(body):
    """Shoulder width relative to the mannequin, for shells that keep their shape."""
    return np.linalg.norm(body[...,5,:]-body[...,6,:],axis=-1)/RIG["shoulders"]


def chest_size(body):
    """Width, height and depth of the trunk shells relative to the mannequin."""
    width = girth(body)
    spine = body[...,5:7,:].mean(-2)-body[...,11:13,:].mean(-2)
    return np.stack((width,np.linalg.norm(spine,axis=-1)/RIG["torso"],width),axis=-1)


def head_size(body):
    """Ear distance relative to the mannequin. Rigs without ears keep its head."""
    span = np.linalg.norm(body[...,3,:]-body[...,4,:],axis=-1)
    return np.where(span>1e-8,span/RIG["ears"],1.)


def _planes(body):
    """Unit normals and offsets of the chest planes at the performer's size."""
    normals = NORMALS/np.maximum(1e-8,chest_size(body))[...,None,:]
    norm = np.linalg.norm(normals,axis=-1)
    return normals/norm[...,None],OFFSETS/norm


def chest_frame(body):
    center = body[...,5:7,:].mean(-2)
    up = center-body[...,11:13,:].mean(-2)
    front = np.cross(body[...,5,:]-body[...,6,:],up)
    length = np.linalg.norm(front,axis=-1,keepdims=True)
    if body.ndim==2 and length.item()<1e-8:
        return None
    up /= np.maximum(1e-8,np.linalg.norm(up,axis=-1,keepdims=True))
    front /= np.maximum(1e-8,length)
    return center,np.stack((np.cross(up,front),up,front),axis=-2)


def arm_torso_gap(body, side, elbow=None, wrist=None):
    """Signed conservative gap in metres. Batch candidates have shape (N,K,3).

    Require one separating plane per link, so the test covers the span
    between joints. The shoulder ball joins the chest: start at its rim,
    then grow the upper-arm guard to its full taper beyond the socket.
    """
    sh = 5 if side=="L" else 6
    basis = chest_frame(body)
    if basis is None:
        return np.inf
    center,axes = basis
    shoulder = body[...,sh,:]
    if elbow is None:
        elbow,wrist = body[...,sh+2,:],body[...,sh+4,:]
    if elbow.ndim>shoulder.ndim:
        center,shoulder = center[:,None],shoulder[:,None]
        axes = axes[:,None]
    normals,offsets = _planes(body)
    def margin(p):
        local = (axes @ (p-center)[...,None])[...,0]
        if p.ndim==body.ndim:
            return local @ normals.swapaxes(-1,-2) - offsets[...,None,:]
        return (normals @ local[...,None])[...,0] - offsets
    upper,lower = RIG["armGuardRadii"]
    root = margin(shoulder)
    end = margin(elbow)
    tip = margin(wrist)
    rim = np.minimum(1.,girth(body)*RIG["shoulderRadius"]/np.maximum(1e-8,np.linalg.norm(
        body[...,sh+2,:]-body[...,sh,:],axis=-1)))
    rim = rim[...,None] if elbow.ndim==body.ndim-1 else rim[...,None,None]
    start = root*(1-rim)+end*rim
    mid = (root+2*end)/3 - (upper[0]+2*upper[1])/3
    arm = np.minimum(np.minimum(start,mid),end-upper[1]).max(-1)
    forearm = np.minimum(end-lower[0],tip-lower[1]).max(-1)
    valid = np.linalg.norm(axes[...,2,:],axis=-1)>.99
    return np.where(valid,np.minimum(arm,forearm),np.inf)


def forearm_tangent(body, elbow, wrist, clearance):
    """Choose the least restrictive wrist plane already clear at the elbow."""
    center,axes = chest_frame(body)
    radius,tip = RIG["armGuardRadii"][1]
    normals,offsets = _planes(body)
    normals,offsets = normals @ axes,offsets[:,None]
    root = (elbow-center[:,None]) @ normals.transpose(0,2,1) - offsets
    end = (wrist-center[:,None]) @ normals.transpose(0,2,1) - offsets
    plane = np.where(root>=radius+clearance,end,-np.inf).argmax(-1)
    i,j = np.indices(plane.shape)
    return normals[i,plane], (tip+clearance-root[i,j,plane])[...,None]


def chest_gaps(body,basis,points):
    center,axes = basis
    normals,offsets = _planes(body)
    # A single separating plane must clear both endpoints, hence every
    # interior point too. Its tighter endpoint receives the reaction.
    margin = ((points-center)@axes.T)@normals.T-(offsets+CORD_RADIUS)
    gaps = np.minimum(margin[:-1],margin[1:])
    j = np.arange(len(gaps))
    k = gaps.argmax(1)
    t = (margin[j,k]>margin[j+1,k]).astype(float)
    return gaps[j,k],t,normals[k]@axes
