"""Arm and finger marks on a cord that no hand is tied to."""
import unittest

import numpy as np

from copycat.analysis.calibration import expand_routes, lay_cords, solve_cords
from copycat.motion import RIG
from copycat.physics.armcord import RADII, arm_gaps, sleeve_arc
from copycat.physics.cord import anchor
from calibration_projects import single_plan

COUNT = 3


def plan(nodes, **options):
    data = dict(division="5A",name="arm",sha256="a"*64,fps=30,pixelsPerMeter=400,cordLength=1.,
                ball=[[40,120,1.]]*COUNT,weight=[[80,60,1.]]*COUNT,grips=[[0,50,80,170,80]],
                steps=[dict(startFrame=0,title="t",note="n")],
                depth=[dict(frame=0,shoulderYawDeg=0,rightZ=.3,leftZ=.4,ballZ=[.4],weightZ=.4)],
                axle=dict(axis=[0,0,1],evidence="front",turns=[]),
                routes=[dict(startFrame=0,nodes=nodes)],
                observations=[dict(frame=i,status="uncertain",lines=[]) for i in range(COUNT)])
    return single_plan(data | options)


def rig():
    """Right upper arm level across the picture, with both hands well clear of it."""
    body = np.zeros((COUNT,17,3))
    body[:,:5,1] = .25
    body[:,5],body[:,6] = [.18,0,0],[-.18,0,0]
    body[:,8] = body[:,6]+[-RIG["upperArm"],0.,0.]
    body[:,10] = body[:,8]+[0.,0.,RIG["forearm"]]
    body[:,7] = body[:,5]+[RIG["upperArm"],0.,0.]
    body[:,9] = body[:,7]+[0.,0.,RIG["forearm"]]
    body[:,11],body[:,12] = [.1,-.5,0],[-.1,-.5,0]
    body[:,13],body[:,14] = [.1,-.9,0],[-.1,-.9,0]
    body[:,15],body[:,16] = [.1,-1.3,0],[-.1,-1.3,0]
    hands = {}
    for side,j in (("L",9),("R",10)):
        hand = np.repeat(body[:,j,None],21,axis=1)
        for k in range(20):
            digit,joint = divmod(k,4)
            hand[:,k+1] += [(digit-2)*.02,0.,.05+.022*joint]
        hands[side] = hand
    return body,hands


def solve(spec, ball=(-.32,-.35,.15), weight=(-.32,.05,-.35)):
    body,hands = rig()
    frames = lay_cords(body,hands,np.arange(COUNT)/30,spec,lambda p:p,
                       [np.tile(ball,(COUNT,1))],np.tile(weight,(COUNT,1)))
    return body,solve_cords(frames,spec)


class SleeveWraps(unittest.TestCase):
    def test_free_cord_stays_round_the_upper_arm(self):
        wrap = dict(type="upperArm",side="R",keys=[[0,.5,120,-120]],evidence="绳弧压过上臂前侧")
        body,frames = solve(plan(["CW","sleeve","Y0"],bodyWraps={"sleeve":wrap}))
        shoulder,elbow = body[0,6],body[0,8]
        axis = (elbow-shoulder)/np.linalg.norm(elbow-shoulder)
        for f in frames:
            points = np.array([anchor(f,k) for k in f["strings"][0]])
            offset = points-shoulder
            along = offset@axis
            radial = np.linalg.norm(offset-along[:,None]*axis,axis=1)
            near = (along>0)&(along<RIG["upperArm"])&(radial<RADII[0].max()+.015)
            self.assertGreater(near.sum(),4)
            self.assertGreater(offset[near,2].max(),RADII[0].min()*.8)
            self.assertGreaterEqual(arm_gaps(body[0],points)[0].min(),-1e-6)

    def test_upper_arm_runs_from_elbow_to_shoulder(self):
        body = rig()[0][0]
        for along,end in ((0.,8),(1.,6)):
            points = sleeve_arc(body,"R",along,0,180,limb="upperArm")
            np.testing.assert_allclose(points[:,0],body[end,0],atol=1e-9)
            self.assertGreater(arm_gaps(body,points)[0][2].min(),0)

    def test_single_tied_cord_still_rejects_sleeve_wraps(self):
        wrap = dict(type="wrist",side="R",keys=[[0,.5,60,300]],evidence="x")
        depth = [dict(frame=0,shoulderYawDeg=0,rightZ=.3,leftZ=.4,ballZ=[.4])]
        with self.assertRaisesRegex(ValueError,"该组别不支持"):
            plan(["R10","sleeve","Y0"],bodyWraps={"sleeve":wrap},division="1A",weight=None,depth=depth)


class FreeCordMarks(unittest.TestCase):
    def test_arm_contact_needs_the_sleeve_that_carries_it(self):
        marks = dict(armContact=[[0,.4,0.]])
        with self.assertRaisesRegex(ValueError,"armContactSide"):
            plan(["CW","arm","Y0"],**marks)
        body = rig()[0]
        for side,elbow in (("L",7),("R",8)):
            spec = plan(["CW","arm","Y0"],armContactSide=side,**marks)
            paths,_ = expand_routes(body,spec.ropes[0],lambda p:p)
            point = np.asarray(paths[0][1])
            expected = body[0,elbow]+.4*(body[0,elbow-2]-body[0,elbow])
            self.assertLess(np.linalg.norm(point-expected),.07)
        solve(spec)

    def test_exit_direction_and_free_finger_pose_are_accepted(self):
        solve(plan(["CW","Y0"],armSide=[[0,2,[0.,0.,1.],.003]]))
        pose = dict(digit="RThumb",evidence="拇指竖起",
                    keys=[[0,[20.,20.,10.],[25.,45.,15.],[28.,70.,20.],[30.,90.,22.]]])
        spec = plan(["CW","Y0"],fingerPoses=[pose])
        (frame,digit,_), = spec.priors["R"]
        self.assertEqual((frame,digit),(0,0))

    def test_strand_returns_round_a_finger(self):
        marks = [dict(start=0,end=2,joint="L7",side=1,evidence="回股绕食指")]
        spec = plan(["CW","Y0","L7","Y0"],fingerReturns=marks,cordLength=1.6)
        _,hands = rig()
        ball = hands["L"][0,7]+[-.02,-.25,.02]
        _,frames = solve(spec,ball=ball,weight=ball+[-.3,-.2,.0])
        self.assertTrue(any(isinstance(k,dict) and k["joint"]=="L7" for k in frames[0]["strings"][0]))

    def test_marks_that_assume_a_tied_hand_stay_closed(self):
        for name,value in (("traced",[]),("guideDepthMm",[]),("armTransfers",[])):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,"固定系绳"):
                plan(["CW","Y0"],**{name:value})


if __name__ == "__main__":
    unittest.main()
