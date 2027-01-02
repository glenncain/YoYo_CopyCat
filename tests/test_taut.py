"""Followed strands are redrawn straight and calm, loops stay loops."""
import unittest

import numpy as np

from copycat.analysis.taut import LOOP, steady
from copycat.analysis.trace import Course, straighten
from copycat.checks.linecheck import distances

SCALE = 500.
A,B = np.array([100.,100.]),np.array([400.,160.])
ENDS = [[A,B]]*9
U = np.linspace(0,1,40)[:,None]


def strand(bend=0., noise=0., seed=0):
    across = np.array([-.196,.981])
    rough = np.random.default_rng(seed).normal(0,noise,(40,1))*np.sin(np.pi*U)
    return A+(B-A)*U+across*(bend*SCALE*np.sin(np.pi*U)+rough)


class Taut(unittest.TestCase):
    def test_ripples_become_one_straight_line(self):
        drawn = steady({i:strand(noise=4,seed=i) for i in range(8)},SCALE,ENDS)
        for points in drawn.values():
            self.assertEqual(len(points),2)
            np.testing.assert_allclose(points,[A,B],atol=1e-6)

    def test_a_loop_keeps_its_depth(self):
        drawn = steady({i:strand(3*LOOP) for i in range(8)},SCALE,ENDS)
        for points in drawn.values():
            self.assertLess(distances(strand(3*LOOP),[points]).max(),.006*SCALE)

    def test_one_odd_exposure_does_not_make_a_loop(self):
        given = {i:strand(3*LOOP if i == 4 else 0) for i in range(9)}
        self.assertLessEqual(len(steady(given,SCALE,ENDS)[4]),4)

    def test_a_support_beside_the_string_gives_a_short_turn(self):
        hook = A+[0,.03*SCALE]
        points = np.vstack([hook,strand()])
        for drawn in steady({i:points for i in range(8)},SCALE,ENDS).values():
            np.testing.assert_allclose(drawn[[0,-1]],[hook,B],atol=1e-6)
            middle = strand()[12:-5]
            self.assertLess(distances(middle,[drawn]).max(),.004*SCALE)

    def test_a_line_that_stops_short_runs_on_to_its_support(self):
        for beside,reached in ((.01,True),(.1,False)):
            ball = B+[0,beside*SCALE]
            for drawn in steady({i:strand()[:25] for i in range(8)},SCALE,[[A,ball]]*8).values():
                np.testing.assert_allclose(drawn[-1],ball if reached else strand()[24],atol=1e-6)

    def test_a_line_to_a_support_outside_the_picture_stops_at_the_edge(self):
        found = {0:[Course(strand()-[200,0],0,True,supports=[A-[200,0],B-[200,0]])]}
        found[0][0].points = found[0][0].points[20:]
        straighten(found,[["a","b"]],[set()],SCALE)
        self.assertGreaterEqual(found[0][0].points.min(),0)
        self.assertGreater(len(found[0][0].points),10)

    def test_unseen_strands_and_strands_round_an_arm_are_left_alone(self):
        rough = strand(noise=4)
        found = {0:[Course(rough,k,k != 1,supports=[A,B]) for k in range(3)]}
        straighten(found,[["a","b","c","d"]],[{2}],SCALE)
        self.assertEqual([len(course.points) for course in found[0]],[2,40,40])


if __name__ == "__main__":
    unittest.main()
