"""Listing every bad exposure, and solving one section of a longer clip."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from copycat.analysis import analyze as analysis
from copycat.analysis.calibration import between, pose_cords, solve_all
from copycat.analysis.sampling import SamplingPlan
from copycat.analysis.splice import deviation, splice
from copycat.motion import FrameError, Motion, frame_list
from calibration_projects import single_plan

COUNT = 48


def plan(xs, *, cord=.9):
    steps = [dict(startFrame=0,title="test",note="test")]
    depth = [dict(frame=0,shoulderYawDeg=0,rightZ=.35,leftZ=.4,ballZ=[.28],weightZ=.4)]
    return single_plan(dict(
        division="5A",name="section",sha256="a"*64,fps=30,pixelsPerMeter=500,cordLength=cord,
        ball=[[float(x),350.,1.] for x in xs],weight=[[300.,350.,1.]]*len(xs),
        grips=[[0,175,100,360,100]],steps=steps,depth=depth,
        axle=dict(axis=[0,0,1],evidence="front",turns=[]),
        guides=dict(sag=[[0,230,420],[len(xs)-1,240,410]]),
        routes=[dict(startFrame=0,nodes=["CW","sag","Y0"])],
        observations=[dict(frame=i,status="uncertain",lines=[]) for i in range(len(xs))]))


def pose(spec):
    n = len(spec.axes)
    points = np.zeros((n,133,2))
    points[:,5,0],points[:,6,0] = 350,150
    return pose_cords(points,np.zeros((n,133)),np.arange(n)/30,spec)


def motion(frames, steps):
    return Motion(version="yoyo/4",source="agent",division="5A",name="section",fps=30,
                  frames=frames,duration=len(frames)/30,steps=steps)


class BadExposures(unittest.TestCase):
    def test_runs_and_gaps(self):
        self.assertEqual(frame_list([2,3,4,9]),"2–4、9")
        self.assertEqual(between([4,5,8],0,12),[(0,3),(6,7),(9,12)])
        self.assertEqual(between([0,2,4],0,4),[])

    def test_every_unreachable_exposure_is_named_at_once(self):
        xs = np.full(COUNT,160.)
        xs[[9,30,31]] = 900
        with self.assertRaisesRegex(FrameError,"第 9、30–31 帧") as caught:
            pose(plan(xs))
        self.assertEqual(sorted(caught.exception.reasons),[9,30,31])

    def test_later_passes_are_checked_between_earlier_failures(self):
        stages = [{40,41},{7,90},{8,120}]
        def solve(frames, spec):
            for stage in stages:
                hits = {i:"stop" for i,f in enumerate(frames) if f["id"] in stage}
                if hits:
                    raise FrameError(hits)
            return frames
        spec = SimpleNamespace(section=lambda lo,hi: None)
        frames = [dict(id=i) for i in range(130)]
        with patch("copycat.analysis.calibration.solve_cords",solve):
            with self.assertRaises(FrameError) as caught:
                solve_all(frames,spec)
            self.assertEqual(sorted(caught.exception.reasons),sorted(set.union(*stages)))
            stages.clear()
            self.assertEqual(solve_all(frames,spec),frames)


class Sections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xs = 160+30*np.sin(np.arange(COUNT)/6)
        cls.spec = plan(cls.xs)
        cls.posed,steps = pose(cls.spec)
        cls.clip = motion(solve_all(cls.posed,cls.spec),steps)

    def test_unchanged_marks_reproduce_the_clip_and_keep_the_rest(self):
        merged,summary = splice(self.clip,self.posed,self.spec,22,25)
        start,stop = summary["frames"]
        self.assertTrue(0 < start <= 22 and 25 <= stop < COUNT-1)
        self.assertLess(max(summary["seamMm"]),1)
        self.assertEqual((summary["seamCrossings"],summary["staleFrames"]),([],[]))
        old = [f.model_dump(exclude_none=True) for f in self.clip.frames]
        self.assertEqual(merged[:start]+merged[stop+1:],old[:start]+old[stop+1:])
        self.assertLess(max(deviation(a,b) for a,b in zip(old,merged)),2)
        motion(merged,self.clip.steps)

    def test_corrected_section_and_forgotten_edits(self):
        xs = self.xs.copy()
        xs[23:25] += 15
        xs[2] += 15
        spec = plan(xs)
        merged,summary = splice(self.clip,pose(spec)[0],spec,23,24)
        self.assertEqual(summary["staleFrames"],[2])
        self.assertAlmostEqual(merged[23]["balls"][0][0]-self.clip.frames[23].balls[0][0],.03,places=4)

    def test_base_must_share_the_material(self):
        spec = plan(self.xs,cord=1.)
        with self.assertRaisesRegex(ValueError,"绳长"):
            splice(self.clip,self.posed,spec,10,12)
        with self.assertRaisesRegex(ValueError,"帧数"):
            splice(self.clip,self.posed[:-1],self.spec,10,12)


class PoseCache(unittest.TestCase):
    def test_second_solve_skips_the_pose_model_and_old_clips_expire(self):
        clock = SamplingPlan(source_fps=30.,total=2,stride=1)
        pixels = SimpleNamespace(points=np.ones((2,133,2)),scores=np.zeros((2,133)),times=[0.,1/30],plan=clock)
        with TemporaryDirectory() as folder, \
                patch.object(analysis,"extract_pixels",return_value=pixels) as extract, \
                patch.object(analysis,"open_video",return_value=nullcontext((clock,iter(())))):
            cache = Path(folder)/"poses"
            def run(key):
                marks = Marks(sha256=key)
                return analysis.calibrated_pixels("v.mp4","5A",lambda n:None,marks,cache)
            first,again = run("a"),run("a")
            self.assertEqual(extract.call_count,1)
            np.testing.assert_array_equal(first[0],again[0])
            for k in range(analysis.POSE_CACHE+2):
                run(f"clip{k}")
            self.assertEqual(len(list(cache.iterdir())),analysis.POSE_CACHE)
            analysis.calibrated_pixels("v.mp4","5A",lambda n:None,Marks(sha256="b"))
            self.assertEqual(extract.call_count,analysis.POSE_CACHE+4)


class Marks(dict):
    def check_timeline(self, plan):
        pass


if __name__ == "__main__":
    unittest.main()
