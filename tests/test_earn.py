"""String hangs loose only where the picture, the motion or the exposures around it give a reason."""
import unittest

import numpy as np

from copycat.analysis.earn import Strand, free, shown, unearned
from test_refine import SCALE, drawn, frame

KEY = ("a","b")


def strand(bow=.03, loop=False, hangs=False):
    return Strand(KEY,np.zeros((2,2)),bow,loop,hangs)


def rows(*strands):
    return [{KEY:s} for s in strands]


class Slack(unittest.TestCase):
    def test_a_bow_without_a_reason_goes(self):
        self.assertEqual(unearned(rows(*[strand()]*3)),[(0,KEY),(1,KEY),(2,KEY)])
        self.assertEqual(unearned(rows(*[strand(bow=.005)]*3)),[])

    def test_a_seen_or_hanging_loop_stays(self):
        self.assertEqual(unearned(rows(*[strand(loop=True)]*3)),[])
        self.assertEqual(unearned(rows(*[strand(hangs=True)]*3)),[])

    def test_a_hidden_loop_is_remembered_from_both_sides(self):
        hidden = [strand()]*4
        self.assertEqual(unearned(rows(strand(loop=True),*hidden[:3],strand(loop=True))),[])
        # Seen on one side only, it lasts as long as the exposures next to it agree.
        self.assertIn((4,KEY),unearned(rows(strand(loop=True),*hidden)))

    def test_one_reading_of_no_load_is_not_enough(self):
        self.assertEqual(len(unearned(rows(strand(),strand(),strand(hangs=True),strand(),strand()))),5)

    def test_string_next_to_a_hand_does_not_count(self):
        f = frame()
        a,b = np.array([0.,.1,0.]),np.array([0.,.6,0.])
        inner,bow = free(np.array([a,(a+b)/2+[.05,0,0],b]),f)
        self.assertAlmostEqual(bow,.05,delta=.004)
        self.assertIsNone(free(np.array([a,a+[0,.03,0]]),f))

    def test_the_picture_shows_a_strand_where_a_line_runs_along_it(self):
        line = np.array([[100.,100.],[300.,100.]])
        self.assertGreater(shown(line,drawn(line),SCALE),.95)
        self.assertLess(shown(line+[0,20],drawn(line),SCALE),.05)
        self.assertEqual(shown(line,None,SCALE),0.)


if __name__ == "__main__":
    unittest.main()
