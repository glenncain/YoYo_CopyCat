import unittest
from unittest.mock import patch

import cv2
import numpy as np

from copycat.analysis import lines, rope
from copycat.analysis.calibration import seen_curves
from copycat.analysis.rope import Strand, Support, carry, follow, length, settle, straight

SCALE = 300.
TOTAL = 300.


def at(*items):
    return [Support(name,np.array(place,float)) for name,place in items]


def strand(a, b, slack=1.):
    p = straight(np.array(a,float),np.array(b,float))
    return Strand(p,slack*length(p),np.zeros_like(p))


class CarryTest(unittest.TestCase):
    def test_release_joins_and_pickup_divides_the_string_where_it_lies(self):
        two = at(("CW",(0,0)),("R7",(100,0)),("Y0",(100,100)))
        one = at(("CW",(0,0)),("Y0",(100,100)))
        held = [strand((0,0),(100,0)),strand((100,0),(100,100))]
        joined, = carry(held,two,one)
        self.assertAlmostEqual(joined.length,200,delta=1)
        # The corner stays where the finger let go.
        self.assertLess(np.linalg.norm(joined.points-[100,0],axis=1).min(),4)
        again = carry([joined],one,at(("CW",(0,0)),("L7",(100,2)),("Y0",(100,100))))
        self.assertEqual([round(s.length,-1) for s in again],[100,100])

    def test_another_finger_of_the_same_hand_keeps_the_strands(self):
        held = [strand((0,0),(100,0),1.5),strand((100,0),(100,100))]
        new = carry(held,at(("CW",(0,0)),("R7",(100,0)),("Y0",(100,100))),
                    at(("CW",(0,0)),("R11",(100,0)),("Y0",(100,100))))
        self.assertAlmostEqual(new[0].length,150,delta=2)


class WeightTest(unittest.TestCase):
    def test_slack_string_falls_and_keeps_its_length(self):
        held = at(("CW",(0,0)),("Y0",(150,0)))
        now = [strand((0,0),(150,0),2.)]
        for _ in range(20):
            now,_ = rope.advance(now,held,held,TOTAL,9.81*SCALE/900)
        p = now[0].points
        self.assertAlmostEqual(length(p),300,delta=12)
        # A hanging string of this length reaches about this far down.
        self.assertGreater(p[:,1].max(),110)
        self.assertLess(p[:,1].max(),145)

    def test_taut_string_stays_straight(self):
        held = at(("CW",(0,0)),("Y0",(0,300)))
        now = [strand((0,0),(0,300))]
        for _ in range(5):
            now,_ = rope.advance(now,held,held,TOTAL,9.81*SCALE/900)
        self.assertLess(abs(now[0].points[:,0]).max(),1)


class PictureTest(unittest.TestCase):
    def scene(self, curve):
        rng = np.random.default_rng(0)
        empty = cv2.GaussianBlur(rng.integers(60,130,(400,400,3),"uint8"),(0,0),6)
        image = empty.copy()
        cv2.polylines(image,[curve.round().astype(np.int32)],False,(70,240,230),2,cv2.LINE_AA)
        return image,empty

    def test_a_loop_is_found_and_the_scenery_is_not(self):
        turn = np.linspace(0,2*np.pi,60)
        ring = np.c_[200+70*np.cos(turn),200+70*np.sin(turn)]
        image,empty = self.scene(ring)
        cv2.line(image,(20,20),(20,380),(20,20,20),2)
        cv2.line(empty,(20,20),(20,380),(20,20,20),2)
        found = lines.find(image,empty,np.array([0,0]),np.array([400,400]))
        self.assertGreater(sum(lines.length(f.points) for f in found),.8*2*np.pi*70)
        for line in found:
            self.assertLess(abs(np.linalg.norm(line.points-200,axis=1)-70).max(),4)

    def test_the_string_keeps_its_loop_while_the_picture_is_hidden(self):
        u = np.linspace(0,np.pi,50)
        loop = np.c_[100+100*(u/np.pi),200+90*np.sin(u)]
        seen = [lines.Line(loop,1.,False,np.zeros(9),1.)]
        held = at(("CW",(100,200)),("Y0",(200,200)))
        window = np.array([[0,0],[400,400]])
        def frame():
            return dict(strings=[["CW","Y0"]])
        with patch.object(rope,"supports",lambda *a:held):
            for way in (follow,settle):
                story = way([frame()]*7,[np.array([200.,200.])]*7,[seen,seen,[],[],seen,seen,seen],
                            [window]*7,TOTAL,SCALE,30)
                for guess in story[1:]:
                    away = rope.distance(loop,guess.strands[0].points).min(1)
                    self.assertLess(away.mean(),.03*SCALE)

    def test_a_tight_strand_is_read_beside_its_supports(self):
        # The replay holds the string 12 pixels below where the picture shows it.
        seen = [lines.Line(np.c_[np.linspace(60,240,30),np.full(30,88.)],1.,False,np.zeros(9),1.)]
        view = rope.view(seen,np.array([290.,300.]),SCALE,np.array([[0,0],[400,400]]))
        new, = rope.measure([strand((50,100),(250,100))],view,SCALE)
        self.assertLess(abs(new.shown[:,1]-88).max(),1)
        self.assertGreater(new.seen,.5)
        # Supports are not moved.
        np.testing.assert_allclose(new.points[[0,-1]],[[50,100],[250,100]])


    def test_a_print_on_the_shirt_is_no_string(self):
        rng = np.random.default_rng(1)
        seam = np.c_[np.linspace(180,220,20),np.full(20,150.)]
        found = []
        for i in range(60):
            a,b = rng.uniform(0,400,(2,2))
            found.append([lines.Line(seam+i,1.,False,np.zeros(9),1.),lines.Line(rope.even(np.array([a,b]),30),1.,False,np.zeros(9),1.)])
        with patch.object(rope,"_torso",lambda frame,ball,scale:(np.array([200.,200.])+ball,np.eye(2))):
            out = rope.worn(found,[None]*60,np.arange(60.)[:,None]*np.ones(2),SCALE)
        self.assertLess(max(line.string for line,_ in out),.2)
        self.assertGreater(np.mean([line.string for _,line in out]),.95)


class StoryTest(unittest.TestCase):
    def guess(self, points, seen):
        points = np.asarray(points,float)
        held = at(("CW",points[0]),("Y0",points[-1]))
        return rope.Guess(0.,0,held,[Strand(points,length(points),0*points,seen=seen)],0.)

    def test_a_hidden_loop_passes_between_what_shows_on_either_side(self):
        u = np.linspace(0,np.pi,rope.NODES)
        def loop(depth):
            return np.c_[100+30*u,200+depth*np.sin(u)]
        chord = straight(*loop(1)[[0,-1]])
        story = [self.guess(loop(80),1.),self.guess(chord,0.),self.guess(chord,0.),self.guess(loop(110),1.)]
        out = rope.bridge(story)
        self.assertEqual([round(g.strands[0].points[:,1].max()-200,-1) for g in out],[80,90,100,110])

    def test_a_hidden_tight_strand_stays_tight(self):
        sag = np.c_[np.linspace(0,200,rope.NODES),60*np.sin(np.linspace(0,np.pi,rope.NODES))]
        flat = straight(sag[0],sag[-1])
        out = rope.bridge([self.guess(flat,1.),self.guess(sag,0.),self.guess(flat,1.)])
        self.assertLess(abs(out[1].strands[0].points[:,1]).max(),1)

    def test_slack_cannot_vanish_at_once(self):
        loop = Strand(straight(np.zeros(2),np.array([30.,0])),200.,np.zeros((rope.NODES,2)))
        taut = Strand(loop.points,30.,loop.speed)
        pulled = Strand(straight(np.zeros(2),np.array([200.,0])),200.,loop.speed)
        self.assertGreater(rope._sudden([loop],[taut],SCALE),.2)
        self.assertGreater(rope._sudden([taut],[loop],SCALE),.2)
        self.assertEqual(rope._sudden([loop],[pulled],SCALE),0)
        # Nor can it run past a finger from one strand to the next.
        self.assertGreater(rope._sudden([loop,taut],[taut,loop],SCALE),.1)
        self.assertEqual(rope._sudden([loop,taut],[loop,taut],SCALE),0)


class Plan(dict):
    index = 0
    budgets = [1.]

    def __init__(self, line, **hint):
        super().__init__(ball=[[400.,400.,1.]])
        self.fit_observations = [dict(lines=[line.tolist()],lineHints=[dict(use="fit",**hint)])]


class LayingTest(unittest.TestCase):
    def lay(self, depth, **hint):
        # The ball lies at the origin of the replay and at 400, 400 in the picture.
        u = np.linspace(0,np.pi,60)
        line = np.c_[400-60*(1-u/np.pi),400-depth*np.sin(u)]
        frame = dict(strings=[["CW","Y0"]],weight=[-.2,0.,.1],balls=[[0.,0.,.1]],axes=[[0.,0.,1.]])
        seen_curves(frame,Plan(line,**hint),0,SCALE)
        return np.array([p for p in frame["strings"][0] if not isinstance(p,str)]).reshape(-1,3)

    def test_a_loop_gets_even_samples_along_its_curve(self):
        path = self.lay(90,span=0)
        self.assertGreater(len(path),14)
        steps = np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
        self.assertLess(steps.max()/steps.min(),1.5)
        self.assertAlmostEqual(path[:,1].max(),.3,delta=.01)

    def test_a_loop_longer_than_the_string_is_drawn_in(self):
        path = self.lay(200,span=0)
        self.assertLessEqual(length(np.vstack([[-.2,0],path[:,:2],[0,0]])),1.)
        self.assertGreater(path[:,1].max(),.3)

    def test_tight_strands_and_unassigned_lines_add_nothing(self):
        self.assertEqual(len(self.lay(5,span=0)),0)
        self.assertEqual(len(self.lay(90)),0)


if __name__ == "__main__":
    unittest.main()
