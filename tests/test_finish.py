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
from copycat.analysis.finish import doubts, finish, obey, sections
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
                               support=lambda frames,*a:np.full(6,worth[frames[0]]),
                               around_project=lambda *a,**k:({},[]),guess_project=lambda *a,**k:({},[]),tauten_project=lambda *a,**k:({},[])):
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

    def obeyed(self, wanted, solve, before=1., after=1.):
        """Apply a rule that wants to change some exposures of a clip of 100."""
        class Clip:
            frames = [SimpleNamespace(model_dump=lambda i=i:dict(at=i,new=False)) for i in range(100)]
            def model_dump(self):
                return {}
        asked = []
        def make(without):
            asked.append(set(without))
            return [i for i in wanted if i not in without]
        with patch.multiple(module,ProcessPoolExecutor=Pool,_resolve=lambda *a:solve(a[-1]),
                            Motion=SimpleNamespace(model_validate=lambda data:data["frames"])):
            frames,changed = obey(make,np.full(100,before),"v","p","5A",Clip(),
                                  lambda frames,first=0:after(frames) if callable(after) else np.full(len(frames),after))
        return frames and [f["at"] for f in frames if f["new"]],changed,asked

    @staticmethod
    def solved(span):
        return ([dict(at=i,new=True) for i in range(span[0],span[-1]+1)],span[0]),None

    def test_only_the_exposures_the_picture_speaks_against_are_given_up(self):
        def after(frames):
            return np.array([0. if f["at"] == 4 and f["new"] else 1. for f in frames])
        new,changed,asked = self.obeyed([3,4,5],lambda span:(([dict(at=i,new=i in span) for i in range(3,6)],3),None),
                                         after=after)
        self.assertEqual((new,changed,asked),([3,5],[3,5],[set(),{4}]))

    def test_rules_are_solved_section_by_section(self):
        self.assertEqual(sections([3,4,9,60,61]),[(3,4,9),(60,61)])
        new,changed,_ = self.obeyed([3,4,9,60,61],self.solved)
        self.assertEqual((new,changed),([*range(3,10),60,61],[3,4,9,60,61]))

    def test_a_blocked_section_gives_up_what_is_in_the_way(self):
        def solve(span):
            if 9 in span:
                return None,FrameError({9:"绳长不足"})
            return self.solved(span)
        new,changed,_ = self.obeyed([3,4,9,60],solve)
        self.assertEqual((new,changed),([3,4,60],[3,4,60]))
        # The exposure that fails need not be one that changed.
        new,changed,_ = self.obeyed([3,4,18,30],
                                    lambda span:(None,FrameError({10:"绳长不足"})) if 4 in span and 18 in span else self.solved(span))
        self.assertEqual(changed,[3,18,30])
        new,changed,asked = self.obeyed([3,4,60],lambda span:(None,ValueError("不收敛")) if 3 in span else self.solved(span))
        self.assertEqual((new,asked[-1]),([60],{3,4}))

    def test_a_section_that_the_picture_contradicts_is_dropped(self):
        self.assertEqual(self.obeyed([3,4],self.solved,after=.95)[1],[3,4])
        self.assertEqual(self.obeyed([3,4],self.solved,after=.8)[:2],(None,[]))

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
