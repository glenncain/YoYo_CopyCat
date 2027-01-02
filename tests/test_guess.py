import unittest

import numpy as np

from copycat.analysis.guess import MOMENT, Guess, best, guesses, improved, key, loads, plausible
from copycat.analysis.refine import Visit
from copycat.physics.cable import crossed, explain, nnls, patterns, sweep, turns

ROUTE = ["CW","R7","Y0"]
BENT = np.array([[0,0],[0,.5],[.5,.5]],float)


def row(*names):
    return [Visit(f"{name}{i}",name) for i,name in enumerate(names)]


def guess(names, points, worth, given=False, seen=None):
    points = np.array(points,float)
    return Guess(row(*names),points,turns(points),worth if seen is None else seen,worth,given)


class CableTests(unittest.TestCase):
    def test_least_squares_never_pushes(self):
        x = nnls(np.array([[1.,0],[0,1]]),np.array([2.,-1]))
        np.testing.assert_allclose(x,[2,0],atol=1e-6)

    def test_a_hanging_body_needs_a_string_above_it(self):
        load = dict(Y0=([0,1],.0655))
        share,pull = explain(["CW","Y0"],np.array([[0,1],[0,0]],float),load)
        self.assertLess(share["Y0"],1e-3)
        self.assertAlmostEqual(pull[0],.0655*9.81,places=3)
        share,_ = explain(["CW","Y0"],np.array([[0,-1],[0,0]],float),load)
        self.assertEqual(share["Y0"],1)

    def test_grip_grows_with_the_wrap_and_limits_the_difference(self):
        rows = patterns(ROUTE,BENT,{"CW","Y0"},grip=.6)
        ratio = (rows[1]/rows[0]).max()
        self.assertAlmostEqual(ratio,np.exp(.6*np.pi/2))
        self.assertAlmostEqual((lambda r:(r[1]/r[0]).max())(patterns(["CW","Y0","R7"],BENT,{"CW","Y0"})),1.15)
        # A light weight alone holds a heavy yo-yo only if the finger helps enough.
        load = dict(Y0=([-1,0],.0655),CW=([0,1],.0124))
        self.assertGreater(explain(ROUTE,BENT,load,grip=.1)[0]["CW"]+explain(ROUTE,BENT,load,grip=.1)[0]["Y0"],.5)
        self.assertLess(sum(explain(ROUTE,BENT,load,grip=1.2)[0].values()),.01)

    def test_a_string_does_not_pass_through_its_support(self):
        def bent(x, y):
            return turns(np.array([[0,0],[x,y],[.5,.5]]))
        self.assertEqual(crossed(bent(.1,.4),bent(.4,.1)),1)
        self.assertEqual(crossed(bent(.1,.4),bent(.1,.4)),0)
        self.assertEqual(crossed(bent(.1,.4),bent(.26,.24)),0)

    def test_the_string_sweeps_to_a_support(self):
        self.assertAlmostEqual(sweep(BENT,1),np.sqrt(.125))


class GuessTests(unittest.TestCase):
    def test_guesses_differ_by_one_support_from_a_route_nearby(self):
        found = guesses([row("CW","R7","Y0"),row("CW","Y0")],0,dict(L7="L7"))
        names = {tuple(v.node for v in each) for each in found.values()}
        self.assertEqual(next(iter(found)),key(row("CW","R7","Y0")))
        for route in (("CW","Y0"),("CW","L7","Y0"),("CW","R7","L7","Y0"),("CW","L7","R7","Y0")):
            self.assertIn(route,names)

    def tables(self, count, gain, seen=None):
        bent,straight = [[0,0],[.02,.5],[0,1]],[[0,0],[0,1]]
        return [{key(row("CW","R7","Y0")):guess(("CW","R7","Y0"),bent,.5,True),
                 key(row("CW","Y0")):guess(("CW","Y0"),straight,.5+gain,seen=seen)} for _ in range(count)]

    def test_a_better_route_wins_only_if_it_is_clearly_better(self):
        for gain,runs in ((.1,0),(.5,1)):
            tables = self.tables(8,gain)
            self.assertEqual(len(improved(tables,best(tables))),runs)

    def test_motion_alone_does_not_change_a_moment(self):
        for count,runs in ((MOMENT-1,0),(MOMENT,1)):
            tables = self.tables(count,2,seen=.5)
            self.assertEqual(len(improved(tables,best(tables))),runs)

    def test_a_route_may_not_drop_string_that_hangs_loose(self):
        frame = dict(balls=[[0,0,0]],weight=[0,.4,0],L=[[.3,.2,0]]*21,R=[[-.3,.2,0]]*21)
        args = [[frame],[np.array([640.,640])],[None],500.]
        short,long = [row("CW","Y0")],[row("CW","L7","Y0")]
        self.assertFalse(plausible([0],short,long,*args,1.1))
        self.assertTrue(plausible([0],short,long,*args,.6))
        self.assertTrue(plausible([0],long,short,*args,1.1))

    def test_a_held_body_says_nothing(self):
        def frame(i, far):
            return dict(t=i/30,balls=[[0,1-.1*i,0]],weight=[far,1,0],confidence=[1.],weightConfidence=1.,
                        L=[[0,1-.1*i,0]]*21,R=[[5,5,0]]*21)
        for each in loads([frame(i,1.) for i in range(9)],"5A"):
            self.assertNotIn("Y0",each)


if __name__ == "__main__":
    unittest.main()
