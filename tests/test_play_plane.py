"""Front play stays in one plane, apart from wraps around the body."""
import unittest

import numpy as np

from copycat.analysis.calibration_spec import PLANE_RAMP, WEIGHT_GAP
from calibration_projects import single_plan

COUNT = 60


def plan(plane, **options):
    data = dict(division="5A",name="plane",sha256="a"*64,fps=30,pixelsPerMeter=500,cordLength=1.,
                ball=[[300.,350.,1.]]*COUNT,weight=[[200.,350.,1.]]*COUNT,grips=[[0,175,100,360,100]],
                steps=[dict(startFrame=0,title="t",note="n")],
                depth=[dict(frame=0,shoulderYawDeg=0,rightZ=.3,leftZ=.5,ballZ=[.6],weightZ=.7),
                       dict(frame=COUNT-1,shoulderYawDeg=20,rightZ=.5,leftZ=.3,ballZ=[.2],weightZ=.3)],
                axle=dict(axis=[-.5,0,.8],evidence="estimate",turns=[]),
                routes=[dict(startFrame=0,nodes=["CW","Y0"])],
                observations=[dict(frame=i,status="uncertain",lines=[]) for i in range(COUNT)])
    if plane is not None:
        data["plane"] = dict(depth=.45,evidence="front play") | plane
    return single_plan(data | options)


def rows(spec):
    return np.array(spec["depth"])


class PlayPlane(unittest.TestCase):
    def test_hands_ball_and_axle_share_the_plane(self):
        spec = plan({"off":[]})
        np.testing.assert_allclose(rows(spec)[:,2:5],.45)
        np.testing.assert_allclose(np.array(spec.axes)[:,0],[[0,0,1]]*COUNT,atol=1e-7)
        np.testing.assert_allclose(rows(spec)[[0,-1],1],[0,20])

    def test_counterweight_stays_within_a_hand_in_front(self):
        weight = rows(plan({"off":[]}))[:,5]
        self.assertAlmostEqual(weight[0],.45+WEIGHT_GAP)
        self.assertAlmostEqual(weight[-1],.45)
        self.assertTrue(((weight>=.45)&(weight<=.45+WEIGHT_GAP+1e-9)).all())

    def test_marked_intervals_keep_their_depth_and_join_smoothly(self):
        loose,spec = plan(None),plan({"off":[[20,30]]})
        keys = rows(loose)
        before = np.stack([np.interp(range(COUNT),keys[:,0],c) for c in keys.T],1)
        after = rows(spec)
        np.testing.assert_allclose(after[20:31],before[20:31],atol=1e-5)
        np.testing.assert_allclose(np.array(spec.axes)[20:31],np.array(loose.axes)[20:31],atol=1e-6)
        np.testing.assert_allclose(after[30+PLANE_RAMP:,2:5],.45)
        self.assertLess(abs(np.diff(after[:,4])).max(),.06)
        np.testing.assert_allclose(np.linalg.norm(np.array(spec.axes)[:,0],axis=1),1,atol=1e-6)

    def test_ball_behind_an_arm_and_body_wraps_leave_the_plane(self):
        behind = rows(plan({},behind=[[25,27,"R"]]))
        self.assertGreater(abs(behind[26,4]-.45),.01)
        wrap = dict(loop=dict(type="elbow",side="R",entry="front",evidence="over the elbow"))
        wrapped = rows(plan({},bodyWraps=wrap,routes=[dict(startFrame=0,nodes=["CW","Y0"]),
                                                      dict(startFrame=40,nodes=["CW","loop","Y0"])]))
        np.testing.assert_allclose(wrapped[:40-PLANE_RAMP,4],.45)
        np.testing.assert_allclose(wrapped[40:,4],rows(plan({"off":[[40,59]]}))[40:,4])

    def test_bad_interval_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"plane.off"):
            plan({"off":[[50,COUNT]]})


if __name__ == "__main__":
    unittest.main()
