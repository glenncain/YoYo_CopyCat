"""Finding string that goes round a hand, and leading the route there."""
import unittest

import numpy as np

from copycat.analysis import around, refine
from copycat.analysis.around import EDGE, Wrap, crossing, strokes, turn, visits, wraps
from copycat.motion import one_contact_change, reference
from test_refine import BALL, CW, END, LEFT, RIGHT, SCALE, drawn, finger, frame, marks, row, seen


def picture(f, palm=False):
    """Strands from the right hand to the thumb and from the little finger to the yo-yo, as the camera shows them."""
    hand = marks(f)[refine.HANDS["L"]:][:21]
    first,last = seen(f,[RIGHT[1],"Y0"])
    thumb,little = hand[3],hand[17]
    lines = [[first,thumb],[little,last]]+([[thumb,little]] if palm else [])
    return refine.Lines.of([type("Line",(),dict(points=np.linspace(*pair,12),string=1.))() for pair in lines],SCALE)


class Wraps(unittest.TestCase):
    def setUp(self):
        self.frame = frame()
        self.row = row(CW,RIGHT,LEFT,END)

    def found(self, lines, count=12):
        return wraps([self.row]*count,[self.frame]*count,[marks(self.frame)]*count,[BALL]*count,lines*count,SCALE)

    def test_two_separate_strands_go_round_the_hand(self):
        wrap, = self.found([picture(self.frame)])
        self.assertEqual((wrap.first,wrap.last,wrap.visit,wrap.side),(0,11,"l","back"))
        self.assertEqual({(wrap.enter-1)//4,(wrap.leave-1)//4},{0,4})
        self.assertTrue(all(strand is not None for strand in wrap.strands[5]))

    def test_string_on_the_palm_crosses_in_front(self):
        self.assertEqual(self.found([picture(self.frame,palm=True)])[0].side,"front")
        hand = marks(self.frame)[refine.HANDS["L"]:][:21]
        self.assertGreater(crossing(picture(self.frame,palm=True),hand,(3,17),SCALE),.8)
        self.assertLess(crossing(picture(self.frame),hand,(3,17),SCALE),.1)

    def test_one_finger_and_a_short_glimpse_are_no_wrap(self):
        points = seen(self.frame,[node for _,node in (CW,RIGHT,LEFT,END)])
        self.assertEqual(self.found([drawn(points)]),[])
        self.assertEqual(self.found([picture(self.frame)],1),[])
        self.assertEqual(self.found([None]),[])

    def test_lines_keep_their_number(self):
        self.assertEqual(len(strokes(picture(self.frame,palm=True),SCALE)),3)

    def test_the_wrap_replaces_every_contact_of_the_visit(self):
        both = row(CW,RIGHT,LEFT,("l2",finger("L",11)),END)
        self.assertEqual(visits(both),[(1,1),(2,3)])
        wrap = Wrap(0,5,"l",17,2,"back",{},3.)
        new = turn(both,wrap)
        self.assertEqual([reference(v.node) for v in new],["CW","R7","L17","L2","Y0"])
        self.assertEqual([v.node["side"] for v in new[2:4]],["back"]*2)

    def test_the_release_fits_into_the_last_exposures(self):
        f = self.frame
        wrap = Wrap(0,5,"l",17,2,"back",{},3.)
        rows = [turn(self.row,wrap)]*6+[row(CW,RIGHT,END)]*3
        around._let_go(rows,wrap,[f]*9,1.1)
        self.assertEqual(rows[6],row(CW,RIGHT,END))
        for a,b in zip(rows,rows[1:]):
            self.assertTrue(one_contact_change([v.node for v in a],[v.node for v in b]))

    def test_joints_are_on_different_fingers(self):
        worth = np.full((9,len(EDGE),len(EDGE)),1.)
        _,first,last,j,k = around._best(worth)
        self.assertEqual((first,last),(0,8))
        self.assertNotEqual((EDGE[j]-1)//4,(EDGE[k]-1)//4)


if __name__ == "__main__":
    unittest.main()
