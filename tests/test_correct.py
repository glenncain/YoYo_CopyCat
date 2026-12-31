"""Points dragged over the source video, from the page to a new revision."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

import server
from copycat.analysis.calibration import solve_all
from copycat.analysis.correct import DraggedPoint, View, correct, spread, tracking_marks, view_of
from copycat.motion import Motion, motion_json
from copycat.physics.cord import anchor
from test_section_solving import plan, pose

COUNT = 50


def solved(count):
    spec = plan(np.linspace(240,260,count))
    return Motion(version="yoyo/4",source="agent",name="test",division="5A",fps=30,duration=count/30,
                  steps=[dict(t=0,title="test",note="test")],frames=solve_all(pose(spec)[0],spec))


def mark(frame, target, view, xy, at=None):
    (ox,oy),scale = view.origin[frame],view.scale[frame]
    return DraggedPoint(frame=frame,target=target,x=ox+scale*xy[0],y=oy-scale*xy[1],at=at)


class SpreadTest(unittest.TestCase):
    def test_a_lone_correction_fades_and_near_ones_join(self):
        lone = spread({10:np.array([1.,0.])},30)[:,0]
        self.assertEqual(lone[10],1)
        self.assertTrue(np.all(np.diff(lone[10:16])<0))
        self.assertEqual(lone[15:].max(),0)
        joined = spread({5:np.array([1.,0.]),15:np.array([0.,1.])},30)
        np.testing.assert_allclose(joined[10],[.5,.5])
        apart = spread({5:np.array([1.,0.]),25:np.array([0.,1.])},30)
        self.assertEqual(np.abs(apart[15]).max(),0)


class CorrectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip = solved(COUNT)
        cls.view = View(width=640,height=640,origin=[(250.,150.)]*COUNT,scale=[500.]*COUNT)

    def test_a_dragged_object_lands_on_the_mark_and_far_frames_stay(self):
        old = self.clip.frames[25]
        for target,point in (("Y0",old.balls[0]),("CW",old.weight)):
            goal = np.array(point[:2])+[.02,.02]
            result,sections = correct(self.clip,self.view,[mark(25,target,self.view,goal)])
            f = result.frames[25]
            np.testing.assert_allclose((f.weight if target=="CW" else f.balls[0])[:2],goal,atol=1e-4)
            self.assertEqual(result.frames[0],self.clip.frames[0])
            self.assertEqual(result.frames[-1],self.clip.frames[-1])
            self.assertEqual(len(sections),1)

    def test_a_dragged_string_passes_through_the_mark(self):
        f = self.clip.frames[25].model_dump(exclude_none=True)
        xyz = np.array([anchor(f,key) for key in f["strings"][0]])
        s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
        middle = [np.interp(.5,s/s[-1],axis) for axis in xyz.T]
        goal = np.array(middle[:2])+[.0,.015]
        result,_ = correct(self.clip,self.view,[mark(25,"cord0",self.view,goal,.5)])
        f = result.frames[25].model_dump(exclude_none=True)
        path = np.array([anchor(f,key) for key in f["strings"][0]])[:,:2]
        dense = np.concatenate([np.linspace(a,b,50) for a,b in zip(path,path[1:])])
        self.assertLess(np.linalg.norm(dense-goal,axis=1).min(),.005)

    def test_points_that_do_not_fit_the_replay_are_refused(self):
        for bad in (DraggedPoint(frame=COUNT,target="Y0",x=1,y=1),DraggedPoint(frame=0,target="Y1",x=1,y=1),
                    DraggedPoint(frame=0,target="cord0",x=1,y=1),DraggedPoint(frame=0,target="Y0",x=1,y=1,at=.5)):
            with self.subTest(bad),self.assertRaises(ValueError):
                correct(self.clip,self.view,[bad])
        same = self.clip.frames[3].balls[0]
        with self.assertRaisesRegex(ValueError,"相同"):
            correct(self.clip,self.view,[mark(3,"Y0",self.view,same)])

    def test_tracker_marks_group_objects_by_frame(self):
        points = [DraggedPoint(frame=7,target="CW",x=3,y=4),DraggedPoint(frame=2,target="Y0",x=1,y=2),
                  DraggedPoint(frame=7,target="Y0",x=5,y=6)]
        self.assertEqual(tracking_marks(self.clip,points),[(2,[1,2,1],None),(7,[5,6,1],[3,4,1])])
        with self.assertRaises(ValueError):
            tracking_marks(self.clip,[DraggedPoint(frame=2,target="cord0",x=1,y=2,at=.5)])

    def test_the_video_match_needs_the_same_frames(self):
        with self.assertRaisesRegex(ValueError,"采样帧数"):
            view_of(self.clip,np.zeros((COUNT-1,133,2)),np.ones(COUNT-1),(640,640))


class RetrackTest(unittest.TestCase):
    def test_each_round_keeps_earlier_marks_and_the_original(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            seen = []
            draft = solved(3).model_copy(update=dict(source="estimate"))
            def analyze(*args,marks,**kwargs):
                seen.append(marks)
                return draft
            def save(key,clip,original):
                (data/key).mkdir()
                (data/key/"motion.json").write_text(motion_json(clip),"utf8")
                return dict(id=key)
            client = TestClient(server.app,base_url="http://127.0.0.1")
            first = "a"*32
            with patch.multiple(server,DATA=data,original_video=lambda key:data,save_revision=save), \
                    patch("copycat.analysis.analyze.analyze",analyze):
                save(first,draft,None)
                before = (data/first/"motion.json").read_bytes()
                def fix(key,x):
                    job = client.post(f"/api/clips/{key}/correct",json=dict(points=[x])).json()["id"]
                    for _ in range(200):
                        row = client.get(f"/api/jobs/{job}").json()
                        if "progress" not in row:
                            return row["clip"]["id"]
                        time.sleep(.02)
                second = fix(first,dict(frame=0,target="Y0",x=10,y=20))
                fix(second,dict(frame=0,target="CW",x=30,y=40))
                self.assertEqual((data/first/"motion.json").read_bytes(),before)
        self.assertEqual(seen,[[(0,[10,20,1],None)],[(0,[10,20,1],[30,40,1])]])


if __name__ == "__main__":
    unittest.main()
