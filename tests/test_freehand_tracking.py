import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from copycat.analysis.analyze import cord_rays, fill_missing, marks_by_exposure
from copycat.analysis.freehand import Collector, follow
from copycat.analysis.observe import confirmed, prepare
from copycat.assets import digest
from copycat.motion import ROOT

SIZE = (240,320)


def scene(count=40):
    """A bright red ball and a dim grey weight on separate arcs over a dark stage."""
    points = np.zeros((133,2))
    points[[0,5,6,7,8,91,112,100,121]] = [[160,40],[200,80],[120,80],[215,120],[105,120],
                                          [200,150],[120,150],[195,155],[125,155]]
    frames,ball,weight = [],[],[]
    noise = np.random.default_rng(4)
    for t in range(count):
        a = np.array([70+45*np.sin(t*.35),130+45*np.cos(t*.35)])
        b = np.array([255+35*np.cos(t*.5),110+60*np.sin(t*.5)])
        image = np.full((*SIZE,3),14,np.uint8)
        cv2.circle(image,tuple(np.int32(a)),8,(40,40,220),-1)
        cv2.circle(image,tuple(np.int32(b)),4,(52,56,54),-1)
        frames.append(np.clip(image+noise.normal(0,1.5,image.shape),0,255).astype(np.uint8))
        ball.append(a)
        weight.append(b)
    return frames,points,np.array(ball),np.array(weight)


class FreehandTracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frames,points,cls.ball,cls.weight = scene()
        collector = Collector(cord_rays)
        grey = [cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
        for i,f in enumerate(frames):
            collector.add(f,grey[max(0,i-1)],points,80.)
        cls.rows = collector.finish()
        cls.spans = np.full(len(frames),80.)
        cls.unknown = [(np.zeros((len(frames),2)),np.zeros(len(frames))) for _ in range(2)]

    def test_every_exposure_is_shortlisted_once(self):
        self.assertEqual(len(self.rows),len(self.ball))
        for row,a,b in zip(self.rows,self.ball,self.weight):
            for target in (a,b):
                self.assertLess(np.linalg.norm(row.xy-target,axis=1).min(),6)

    def test_short_clip_keeps_one_row_per_exposure(self):
        frames,points,*_ = scene(3)
        collector = Collector(cord_rays)
        for f in frames:
            collector.add(f,f[...,0],points,80.)
        self.assertEqual(len(collector.finish()),3)

    def test_few_marks_separate_a_faint_weight_from_the_ball(self):
        chosen = range(2,40,7)
        marks = [{t:track[t] for t in chosen} for track in (self.ball,self.weight)]
        found = follow(self.rows,self.spans,marks,self.unknown)
        for (xy,score,_),truth in zip(found,(self.ball,self.weight)):
            right = np.linalg.norm(xy-truth,axis=1)<8
            self.assertGreaterEqual(right.sum(),36)
            np.testing.assert_allclose(xy[list(chosen)],truth[list(chosen)])
            self.assertTrue((score[list(chosen)]==1).all())
            self.assertTrue(((score>=0)&(score<=1)).all())

    def test_mark_wins_even_where_nothing_moved(self):
        marks = [{5:np.array([12.,14.])},{}]
        (xy,score,_),_ = follow(self.rows,self.spans,marks,self.unknown)
        self.assertEqual(xy[5].tolist(),[12,14])
        self.assertEqual(score[5],1)

    def test_blank_clip_reports_nothing(self):
        collector = Collector(cord_rays)
        image = np.zeros((*SIZE,3),np.uint8)
        for _ in range(5):
            collector.add(image,image[...,0],scene(1)[1],80.)
        for xy,score,_ in follow(collector.finish(),np.full(5,80.),[{},{}],
                                 [(np.zeros((5,2)),np.zeros(5))]*2):
            self.assertFalse(score.any())
            hand = np.full((5,2),50.)
            fill_missing(xy,score,hand,np.full(5,80.))
            self.assertTrue(np.isfinite(xy).all())

    def test_repeated_exposures_share_one_mark(self):
        ball,weight = marks_by_exposure([(0,[1,2,.9],None),(3,None,[5,6,1])],[0,1,3],[0,1,1,2])
        self.assertEqual({k:v.tolist() for k,v in ball.items()},{0:[1,2]})
        self.assertEqual({k:v.tolist() for k,v in weight.items()},{2:[5,6]})


class Marks(unittest.TestCase):
    def test_marks_must_belong_to_the_video_and_division(self):
        video = ROOT/"resources"/"examples"/"5A.mp4"
        rows = [dict(frame=i,status="pending",lines={}) for i in range(3)]
        with TemporaryDirectory() as folder:
            ledger = Path(folder)/"observations.json"

            def write(**changes):
                ledger.write_text(json.dumps(dict(sha256=digest(video),fps=30,observations=rows)|changes))

            write()
            with self.assertRaisesRegex(ValueError,"没有标记"):
                confirmed(ledger,digest(video))
            rows[1].update(balls=[[10,20,.8]],weight=[30,40,1])
            write()
            self.assertEqual([m[0] for m in confirmed(ledger,digest(video))[1]],[1])
            with self.assertRaisesRegex(ValueError,"配重组"):
                prepare(video,Path(folder)/"wrong",division="1A",marks=ledger)
            write(sha256="0"*64)
            with self.assertRaisesRegex(ValueError,"摘要"):
                prepare(video,Path(folder)/"other",division="5A",marks=ledger)
            self.assertFalse((Path(folder)/"wrong").exists())
            self.assertFalse((Path(folder)/"other").exists())


if __name__ == "__main__":
    unittest.main()
