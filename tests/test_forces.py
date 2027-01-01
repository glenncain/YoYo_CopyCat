import unittest

import numpy as np

from copycat.checks.diagnostics import tension_review
from copycat.motion import CATALOG, material_pins
from copycat.physics.drape import drape
from copycat.physics.forces import read_forces

GRAVITY = 9.81
MASS = CATALOG["profiles"]["butterfly"]["massGrams"]/1000
WEIGHT = CATALOG["counterweight"]["massGrams"]/1000


def scene(balls, path, *, weights=None, fps=30):
    """A hand at the origin. Only the bodies and the cord matter here."""
    hand = [[0.,0.,0.]]*21
    frames = [dict(t=i/fps,L=hand,R=hand,balls=[list(map(float,ball))],strings=[path(ball)])
              for i,ball in enumerate(balls)]
    for f,weight in zip(frames,weights if weights is not None else ()):
        f["weight"] = list(map(float,weight))
    return frames


def tied(ball):
    return ["R10",(np.array(ball)/2).tolist(),"Y0"]


class Forces(unittest.TestCase):
    def test_a_hanging_ball_pulls_with_its_weight(self):
        for force in read_forces(scene([[0,-.5,0]]*9,tied),0,"1A"):
            self.assertAlmostEqual(force.pull[0],MASS*GRAVITY,places=6)

    def test_a_swinging_ball_adds_its_centripetal_force(self):
        t = np.arange(40)/30
        angle = 1.2*np.cos(3.5*t)
        speed = -4.2*np.sin(3.5*t)
        balls = .5*np.c_[np.sin(angle),-np.cos(angle),0*t]
        forces = read_forces(scene(balls,tied),0,"1A")
        # A prescribed swing also needs a push along the circle, which no cord gives.
        expected = MASS*(GRAVITY*np.cos(angle)+.5*speed**2)
        for i in range(3,37):
            if forces[i].pull[0] is not None:
                self.assertAlmostEqual(forces[i].pull[0],expected[i],delta=.06)
        self.assertGreater(sum(f.pull[0] is not None for f in forces),25)

    def test_free_fall_is_slack_and_a_held_ball_is_unread(self):
        t = np.arange(12)/30
        fall = np.c_[0*t,-.3-4.905*t*t,0*t]
        self.assertLess(max(f.pull[0] for f in read_forces(scene(fall,tied),0,"1A")),1e-6)
        # Resting above the hand, the ball would need a cord that pushes.
        for force in read_forces(scene([[0,.4,0]]*9,tied),0,"1A"):
            self.assertIsNone(force.pull[0])

    def test_both_sides_of_the_axle_share_the_load(self):
        def mounted(ball):
            return ["R10",{"joint":"L7","point":[.3,0.,0.]},"Y0",{"joint":"L7","point":[-.3,0.,0.]},"Y0"]
        force = read_forces(scene([[0,-.3,0]]*9,mounted),0,"1A")[4]
        self.assertEqual(force.pins,[0,1,2,3,4])
        angle = np.cos(np.pi/4)
        total = np.array([-force.pull[1]+force.pull[2]+force.pull[3],sum(force.pull[1:])])*angle
        np.testing.assert_allclose(total[1],0 if force.pull[1] is None else MASS*GRAVITY,atol=.02)
        self.assertLess(abs(total[0]),.03)

    def test_a_counterweight_has_its_own_load(self):
        force = read_forces(scene([[.2,-.4,0]]*9,lambda ball:["CW",{"joint":"L7","point":[.2,0.,0.]},"Y0"],
                                  weights=[[.2,-.1,0]]*9),0,"5A")[4]
        self.assertAlmostEqual(force.pull[1],MASS*GRAVITY,delta=.03)
        self.assertGreater(force.pull[0],WEIGHT*GRAVITY*.9)

    def test_shared_axle_and_a_short_clip_are_unread(self):
        frames = scene([[0,-.5,0]]*9,tied)
        for f in frames:
            f["strings"].append(["L10","Y0"])
        self.assertIsNone(read_forces(frames,0,"3A")[4].pull[0])
        self.assertIsNone(read_forces(scene([[0,-.5,0]]*3,tied),0,"1A")[1].pull[0])

    def test_guessed_positions_and_repeated_video_frames_are_left_out(self):
        t = np.arange(20)/30
        balls = np.c_[0*t,-.3-t,0*t]
        clean = [f.pull[0] for f in read_forces(scene(balls,tied),0,"1A")]
        balls[9] = balls[8]
        balls[13] += [.2,.1,0]
        frames = scene(balls,tied)
        for i,f in enumerate(frames):
            f["confidence"] = [float(i != 13)]
        pulls = [f.pull[0] for f in read_forces(frames,0,"1A")]
        self.assertEqual([i for i in range(20) if clean[i] is not None and pulls[i] is None],[9,13])
        for i in {*range(6,17)}-{9,13}:
            self.assertAlmostEqual(pulls[i],clean[i],places=6)

    def test_the_review_lists_lasting_gaps_only(self):
        frames = scene([[0,-.5,0]]*9,tied)
        for f,value in zip(frames,(1.,None,2.,None,None,None,4.,1.,1.)):
            f["tension"] = [[value]]
        self.assertEqual(tension_review(frames,0),dict(cord=0,readFrames=5,medianN=1.,peakN=4.,peakFrame=6,
                                                       unexplained=[[3,5]]))

    def test_a_free_tip_closes_the_last_strand(self):
        self.assertEqual(material_pins(["R10",[0,0,0],"Y0",[0,0,0],[0,1,0]]),[0,2,4])


class Drape(unittest.TestCase):
    def test_slack_falls_between_fixed_ends_without_stretching(self):
        u = np.linspace(0,1,12)[:,None]
        ends = [np.array([[0.,0,0],[x,0,0]]) for x in np.linspace(.6,.4,7)]
        shapes = [a+u*(b-a) for a,b in ends]
        out = drape(shapes,np.arange(7)/30,np.full(7,.6),np.array([0.,-1,0]))
        depth = [-p[:,1].min() for p in out]
        self.assertGreater(depth[-1],.05)
        for p,(a,b) in zip(out,ends[1:]):
            np.testing.assert_allclose(p[[0,-1]],[a,b],atol=1e-9)
            self.assertLess(np.linalg.norm(np.diff(p,axis=0),axis=1).sum(),.6*1.01)


if __name__ == "__main__":
    unittest.main()
