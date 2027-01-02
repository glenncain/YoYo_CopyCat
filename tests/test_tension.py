import unittest

import numpy as np

from calibration_projects import single_plan
from copycat.physics.cord import anchor, arc
from copycat.physics.fingers import hand_shell_penetrations, penetrations
from copycat.physics.tension import shift_within, tighten
from motion_fixtures import opening_motion


SCALE = 1000


def sagging(count=1):
    """A cord from the tie to a yo-yo in front of the body, with loose material."""
    frame = opening_motion().model_dump()["frames"][0]
    frames = []
    for i in range(count):
        f = {key:value for key,value in frame.items() if key != "strings"}
        start = anchor(f,"R10")
        end = start+[0,-.1,.45]
        f["balls"] = [end.tolist()]
        u = np.linspace(0,1,25)[1:-1,None]
        inner = start+u*(end-start)+[0,-.12,0]*np.sin(np.pi*u)
        f["t"] = i/30
        f["strings"] = [["R10",*inner.tolist(),"Y0"]]
        frames.append(f)
    return frames


def points(frame):
    return np.array([anchor(frame,key) for key in frame["strings"][0]])


def bow(frame):
    xyz = points(frame)
    chord = xyz[-1]-xyz[0]
    u = (xyz-xyz[0])@chord/(chord@chord)
    return np.linalg.norm(xyz-xyz[0]-u[:,None]*chord,axis=1).max()


def picture(frames, line):
    """A calibration whose image plane is the frame's own x and y."""
    count = max(2,len(frames))
    spec = dict(division="1A",name="sample",sha256="a"*64,fps=30,pixelsPerMeter=SCALE,cordLength=3,
                ball=[[500,500,1]]*count,grips=[[0,0,0,100,100]],
                steps=[dict(startFrame=0,title="sample",note="sample")],
                depth=[dict(frame=0,shoulderYawDeg=0,rightZ=0,leftZ=0,ballZ=[0])],
                axle=dict(axis=[0,0,1],evidence="front",turns=[]),
                routes=[dict(startFrame=0,nodes=["R10","Y0"])],
                observations=[dict(frame=i,lines=[line],
                                   status="partial") for i in range(count)])
    return single_plan(spec).ropes[0]


def pixels(frame):
    return [500,500]+(points(frame)[:,:2]-frame["balls"][0][:2])*[SCALE,-SCALE]


class Tension(unittest.TestCase):
    def test_unexplained_slack_becomes_a_straight_run(self):
        frames = sagging()
        before = arc(points(frames[0]))[-1]
        tighten(frames,0,"1A",[()]*len(frames))
        xyz = points(frames[0])
        self.assertLess(bow(frames[0]),.02)
        self.assertLess(arc(xyz)[-1],before)
        path = frames[0]["strings"][0]
        self.assertEqual((path[0],path[-1],len(path)),("R10","Y0",25))
        self.assertFalse(penetrations(frames[0],xyz,path)+hand_shell_penetrations(frames[0],xyz,path))

    def test_a_strand_rests_on_a_ball_it_does_not_visit(self):
        frames = sagging()
        xyz = points(frames[0])
        middle = (xyz[0]+xyz[-1])/2
        frames[0]["balls"].append((middle+[0,.01,0]).tolist())
        tighten(frames,0,"1A",[()]*len(frames))
        gaps = [np.linalg.norm(a+np.linspace(0,1,20)[:,None]*(b-a)-frames[0]["balls"][1],axis=1).min()
                for a,b in zip(points(frames[0]),points(frames[0])[1:])]
        self.assertGreater(min(gaps),.025)
        self.assertGreater(bow(frames[0]),.015)

    def test_a_run_takes_no_more_string_than_there_is(self):
        frame, = sagging()
        path = frame["strings"][0]
        before,size = path.copy(),arc(points(frame))[-1]
        # A detour round an obstacle. The first try has no string for it.
        detour = np.array([0,-.1,0])*np.sin(np.linspace(0,np.pi,len(path)))[:,None]
        shift_within(frame,path,0,len(path)-1,detour,size+.01)
        self.assertEqual(path,before)
        shift_within(frame,path,0,len(path)-1,detour,size+1)
        self.assertGreater(arc(points(frame))[-1],size+.01)

    def test_an_open_loop_on_one_axle_stays_open(self):
        frames = sagging()
        end = np.array(frames[0]["balls"][0])
        t = np.linspace(0,2*np.pi,20)[1:-1]
        loop = end+np.c_[.1*np.sin(t),-.1*(1-np.cos(t)),0*t]
        frames[0]["strings"][0] += [*loop.tolist(),"Y0"]
        tighten(frames,0,"1A",[()]*len(frames))
        np.testing.assert_allclose(points(frames[0])[25:-1],loop)

    def test_a_traced_bow_is_kept(self):
        frames = sagging()
        plan = picture(frames,pixels(frames[0]).tolist())
        before = points(frames[0])
        tighten(frames,0,"1A",[()]*len(frames),plan)
        self.assertLess(np.abs(points(frames[0])[:,:2]-before[:,:2]).max(),.012)
        self.assertGreater(bow(frames[0]),.1)

    def test_a_strand_that_carries_the_yoyo_is_straight_however_it_was_traced(self):
        def traced(count):
            frames = sagging(count)
            for i,f in enumerate(frames):
                start = anchor(f,"R10")
                end = start+[.002*i,-.45,.25]
                f["balls"] = [end.tolist()]
                u = np.linspace(0,1,25)[:,None]
                side = start+u*(end-start)+[.02,0,0]*np.sin(np.pi*u)
                f["strings"] = [["R10",*side[1:-1].tolist(),"Y0"]]
            plan = picture(frames,pixels(frames[0]).tolist())
            for i,f in enumerate(frames):
                plan["observations"][i]["lines"] = [pixels(f).tolist()]
            tighten(frames,0,"1A",[()]*len(frames),plan)
            return bow(frames[count//2])
        # One exposure alone says nothing about the pull.
        self.assertGreater(traced(1),.01)
        self.assertLess(traced(16),.003)

    def test_a_deliberate_turn_is_a_corner_between_two_straight_runs(self):
        frames = sagging()
        xyz = points(frames[0])
        before = arc(xyz)[-1]
        tighten(frames,0,"1A",[[xyz[12]]])
        after = points(frames[0])
        np.testing.assert_allclose(after[12],xyz[12],atol=1e-6)
        self.assertLess(arc(after)[-1],before)
        half = after[12:]
        self.assertAlmostEqual(arc(half)[-1],np.linalg.norm(half[-1]-half[0]),delta=.002)

    def test_a_bend_lets_go_over_several_exposures(self):
        frames = sagging(9)
        plan = picture(frames,pixels(frames[0]).tolist())
        for i in range(1,9):
            plan["observations"][i].update(lines=[],masks=[],status="not_visible")
        tighten(frames,0,"1A",[()]*len(frames),plan)
        size = np.array([bow(f) for f in frames])
        self.assertGreater(size[0],.1)
        self.assertLess(size[-1],.02)
        self.assertTrue((np.diff(size)<=1e-6).all())
        self.assertGreater(np.diff(size).min(),-.08)

    def test_a_strand_without_load_falls_until_something_pulls_again(self):
        # The yo-yo is thrown up towards the hand, hangs in free fall and drops back.
        frames = sagging(16)
        rest = np.linalg.norm(points(frames[0])[-1]-points(frames[0])[0])
        for i,f in enumerate(frames):
            t = f["t"]-.25
            end = anchor(f,"R10")+[0,-.45+max(0,.2-4.905*t*t),.1]
            f["balls"] = [end.tolist()]
            start = anchor(f,"R10")
            u = np.linspace(0,1,25)[1:-1,None]
            f["strings"] = [["R10",*(start+u*(end-start)).tolist(),"Y0"]]
        tighten(frames,0,"1A",[()]*len(frames))
        loose = [i for i,f in enumerate(frames) if bow(f) > .03]
        self.assertIn(9,loose)
        self.assertNotIn(0,loose)
        self.assertNotIn(15,loose)
        self.assertLess(max(arc(points(f))[-1] for f in frames),rest+.02)
        self.assertEqual(frames[9]["strings"][0][-1],"Y0")


if __name__ == "__main__":
    unittest.main()
