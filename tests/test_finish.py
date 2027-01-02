"""The standard last stage keeps the best supported version and survives failed steps."""
from pathlib import Path
import json
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from copycat.analysis import finish as module
from copycat.analysis.finish import doubts, finish
from copycat.analysis.trace import take_back
from copycat.motion import FrameError


class Clip(SimpleNamespace):
    def __init__(self, name, count=6):
        super().__init__(name=name,fps=30.,frames=[SimpleNamespace(model_dump=lambda:name)]*count)


class Spec(dict):
    ropes = [dict(ball=[[0,0]]*6)]


class Pool:
    """Runs the work at once in this process."""
    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def submit(self, work, *args):
        result = work(*args)
        return SimpleNamespace(result=lambda:result)


class Finish(unittest.TestCase):
    def run_with(self, worth, failing=(), counts=(3,3), blocked=()):
        blocked = list(blocked)
        def solve(file, folder, *rest):
            if folder.name == "traced" and blocked:
                return None,FrameError({blocked.pop(0):"绳长不足"})
            return (None,ValueError("绳长不足")) if folder.name in failing else (Clip(folder.name),None)
        refined = ({},dict(retimed=2,otherFingers=0))
        with tempfile.TemporaryDirectory() as root, \
                patch.multiple(module,ProcessPoolExecutor=Pool,_solve=solve,lookup=lambda *a,**k:Spec(pixelsPerMeter=500.),
                               trace_project=lambda *a,**k:({},{}),read_lines=lambda *a:[None]*6,
                               refine_project=lambda *a,**k:refined,choose_project=lambda *a,**k:({},dict(frames=list(counts))),
                               sources=lambda folder:{},take_back=lambda files,earlier,frames:files,
                               motion_json=lambda clip:clip.name,
                               support=lambda frames,*a:np.full(6,worth[frames[0]])):
            given = Path(root)/"given"
            given.mkdir()
            report = finish("v",given,"5A",Clip("given"),Path(root)/"out")
            self.assertEqual((Path(root)/"out"/"motion.json").read_text(),report["version"])
            self.assertEqual(json.loads((Path(root)/"out"/"report.json").read_text("utf8")),report)
            self.assertTrue((Path(root)/"out"/"project").is_dir())
        return report

    def test_the_best_supported_version_wins(self):
        worth = dict(given=.5,traced=.7,timing=.8,fingers=.6,mixed=.9)
        self.assertEqual(self.run_with(worth)["version"],"mixed")
        self.assertEqual(self.run_with(worth|dict(mixed=.75))["version"],"timing")

    def test_failed_steps_are_reported_and_left_out(self):
        report = self.run_with(dict(given=.9,traced=.7,timing=.95),failing=("fingers","mixed"))
        self.assertEqual(report["version"],"timing")
        self.assertEqual(set(report["leftOut"]),{"fingers","mixed"})
        report = self.run_with(dict(given=.5),failing=("traced","timing","fingers"))
        self.assertEqual(report["version"],"given")
        self.assertEqual(report["doubts"][0]["frames"],[0,5])

    def test_blocked_exposures_get_their_earlier_lines_back(self):
        report = self.run_with(dict(given=.5,traced=.7,timing=.6,fingers=.6,mixed=.6),blocked=[1,5])
        self.assertEqual(report["version"],"traced")
        self.assertEqual(report["untraced"],[0,1,2,3,4,5])
        self.assertEqual(report["leftOut"],{})
        self.assertIn("traced",self.run_with(dict(given=.5,timing=.4,fingers=.4,mixed=.4),blocked=[1]*4)["leftOut"])

    def test_lines_go_back_with_their_rules(self):
        def layers(name):
            row = dict(frame=0,line=name)
            return {key:json.dumps(data).encode() for key,data in dict(
                observations=dict(observations=[dict(frame=i,lines={name:[]}) for i in (0,1)]),
                hypotheses=dict(cases=dict(main=dict(assignments=[row,dict(row,frame=1)]))),
                constraints=dict(lines=[row])).items()}
        back = {key:json.loads(raw) for key,raw in take_back(layers("auto0"),layers("L1"),{0}).items()}
        self.assertEqual([list(row["lines"]) for row in back["observations"]["observations"]],[["L1"],["auto0"]])
        self.assertEqual([row["line"] for row in back["hypotheses"]["cases"]["main"]["assignments"]],["L1","auto0"])
        self.assertEqual(back["constraints"]["lines"],[dict(frame=0,line="L1")])

    def test_blocked_exposures_survive_the_way_back_from_a_worker(self):
        self.assertEqual(pickle.loads(pickle.dumps(FrameError({3:"绳长不足"}))).reasons,{3:"绳长不足"})

    def test_doubtful_moments_are_joined_and_sorted(self):
        worth = np.ones(40)
        worth[[3,5]],worth[30] = .5,.1
        self.assertEqual([row["frames"] for row in doubts(worth,10)],[[30,30],[3,5]])
        self.assertEqual(doubts(worth,10)[0]["seconds"],[3.,3.])
        self.assertEqual(doubts(np.ones(5),10),[])

    def test_other_divisions_are_refused(self):
        with self.assertRaises(ValueError):
            finish("v",None,"1A",None,None)


if __name__ == "__main__":
    unittest.main()
