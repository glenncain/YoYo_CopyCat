"""Finding the string in the picture, and adding it to a project."""
import hashlib
import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from copycat.analysis import trace
from copycat.analysis.trace import Course, Piece, add_lines, length, respond, select, trace_frame, wrapped
from copycat.checks.linecheck import distances
from copycat.motion import MotionFile, motion_json
from motion_fixtures import opening_motion

SCALE = 500.
BALL = np.array([330.,420.])


def replay():
    """The tie hand above a yo-yo, with one straight strand."""
    frame = opening_motion().model_dump()["frames"][0]
    frame["balls"] = [(np.array(frame["R"][10])+[.02,-.5,.2]).tolist()]
    frame["strings"] = [["R10","Y0"]]
    return frame


def strand(frame):
    (_,xy), = trace.expected(frame,0,BALL,SCALE)
    return xy


def picture(lines, colour=(225,225,235), ground=60):
    image = np.full((720,640,3),ground,"uint8")
    for line in lines:
        cv2.polylines(image,[np.round(line*16).astype(np.int32)],False,colour,2,cv2.LINE_AA,4)
    return image


def piece(points, colour=(8.,8.,8.), key=("a","b",1), offset=(0.,0.), miss=0., cord=0):
    return Piece(cord,key,np.asarray(points,float),np.r_[np.zeros(3),colour],1.,np.array(offset),miss)


def row(n=8, y=100., step=8.):
    return np.c_[np.arange(n)*step+50,np.full(n,y)]


class Picture(unittest.TestCase):
    def test_finds_a_strand_beside_the_expected_one(self):
        frame = replay()
        real = strand(frame)+[9,0]
        found = trace_frame(picture([real]),frame,[BALL],SCALE,[])
        self.assertGreater(sum(length(p.points) for p in found),.4*length(real))
        for p in found:
            self.assertLess(distances(p.points,[real]).max(),2.5)

    def test_a_saved_replay_gives_the_same_strands_as_the_solver(self):
        clip = opening_motion()
        saved = MotionFile.model_validate_json(motion_json(clip)).expanded
        self.assertTrue(any(isinstance(node,tuple) for node in saved.frames[0].model_dump()["strings"][0]))
        ball = np.array([330.,300.])
        for one,two in zip(clip.frames,saved.frames,strict=True):
            fresh = one.model_dump()
            fresh["strings"] = [[list(n) if isinstance(n,tuple) else n for n in path] for path in fresh["strings"]]
            a,b = (list(trace.expected(f,0,ball,1500.)) for f in (fresh,two.model_dump()))
            self.assertTrue(a)
            self.assertEqual([key for key,_ in a],[key for key,_ in b])
            for (_,p),(_,q) in zip(a,b):
                np.testing.assert_allclose(p,q,atol=.5)

    def test_empty_picture_and_scenery_give_nothing(self):
        frame = replay()
        self.assertEqual(trace_frame(picture([]),frame,[BALL],SCALE,[]),[])
        image = picture([strand(frame)+[9,0]])
        self.assertEqual(trace_frame(image,frame,[BALL],SCALE,[trace._look(image)]*3),[])

    def test_an_edge_is_not_a_line(self):
        image = np.full((120,120,3),40,"uint8")
        image[:,60:] = 200
        self.assertLess(respond(image)[0][20:-20,20:-20].max(),trace.KEEP)

    def test_a_wavy_print_is_shortened_or_dropped(self):
        x = np.arange(0,120,4.)
        self.assertIsNotNone(trace._smooth(np.c_[x,.004*x*x]))
        wave = trace._smooth(np.c_[x,12*np.sin(x/6)])
        self.assertTrue(wave is None or length(wave) < 60)

    def test_a_line_that_misses_its_supports_scores_badly(self):
        support = np.array([[50.,100],[250,100]])
        self.assertLess(trace._miss(row(),support),1)
        self.assertGreater(trace._miss(row(y=140.),support),39)


class Selection(unittest.TestCase):
    def test_colour_neighbours_and_supports_decide(self):
        found = {i:[piece(row())] for i in range(10)}
        found[4] = [piece(row()),piece(row(),colour=(8.,-8.,0.)),piece(row(),miss=1.)]
        found[20] = [piece(row())]
        found[30] = [piece(row(n=30))]
        kept = select(found)
        self.assertEqual([len(kept[i]) for i in range(10)],[1]*10)
        self.assertEqual(len(kept[20]),0,"a short piece without a neighbour")
        self.assertEqual(len(kept[30]),1,"a long piece stands alone")

    def test_a_jump_is_not_a_confirmation(self):
        self.assertEqual(select({1:[piece(row())],2:[piece(row(),offset=(40.,0.))]}),{1:[],2:[]})


class Writing(unittest.TestCase):
    def files(self, status="uncertain", lines=None, tracks=1, lines_rules=None, **rules):
        if lines_rules:
            rules["lines"] = lines_rules
        table = dict(observations=[dict(frame=i,status=status,lines=dict(lines or {})) for i in range(3)])
        source = dict(tracks=[{}]*tracks,cases=dict(main={},other={}))
        return {k:json.dumps(v).encode() for k,v in
                dict(observations=table,hypotheses=source,constraints=dict(tracks=[{}]*tracks,**rules)).items()}

    def write(self, files, found):
        files,summary = add_lines(files,found)
        return SimpleNamespace(files=files,summary=summary,**{k:json.loads(v) for k,v in files.items()})

    def test_adds_lines_and_renews_the_digest(self):
        out = self.write(self.files(),{1:[piece(row())]})
        self.assertEqual([r["status"] for r in out.observations["observations"]],
                         ["uncertain","partial","uncertain"])
        self.assertEqual(list(out.observations["observations"][1]["lines"]),["auto-0"])
        self.assertEqual(out.hypotheses["observationsSha256"],
                         hashlib.sha256(out.files["observations"]).hexdigest())
        self.assertEqual(out.summary,dict(lines=1,frames=1,redrawn=0))
        self.assertNotIn("assignments",out.hypotheses["cases"]["main"])

    def test_drawn_lines_stay_and_are_not_repeated(self):
        drawn = dict(mine=row().tolist())
        out = self.write(self.files("partial",drawn),{1:[piece(row(y=101.)),piece(row(y=130.))]})
        lines = out.observations["observations"][1]["lines"]
        self.assertEqual(list(lines),["mine","auto-0"])
        self.assertEqual(lines["mine"],drawn["mine"])
        self.assertEqual(lines["auto-0"][0][1],130)

    def test_redraw_replaces_only_unnamed_lines_along_the_same_string(self):
        drawn = dict(rough=row(y=106.).tolist(),far=row(y=160.).tolist(),named=row(y=105.).tolist())
        rules = [dict(frame=1,line="named",weight=.5)]
        files,summary = add_lines(self.files("partial",drawn,lines_rules=rules),{1:[piece(row(y=100.))]},redraw=True)
        rows = json.loads(files["observations"])["observations"]
        self.assertEqual(list(rows[1]["lines"]),["far","named","auto-0"])
        self.assertEqual(list(rows[0]["lines"]),list(drawn))
        self.assertEqual(summary["redrawn"],1)

    def test_whole_strands_are_bound_to_their_supports(self):
        drawn = dict(chord=row(y=104.).tolist(),hidden=row(y=200.).tolist())
        found = {1:[Course(row(y=100.),0,True),Course(row(y=205.),1,False),
                    Course(np.empty((0,2)),1,False)],2:[]}
        files,summary = add_lines(self.files("partial",drawn),found,redraw=True,
                                  visits=[["start","v1","end"]]*3,case="main")
        rows = json.loads(files["observations"])["observations"]
        # The strand that shows replaces the line drawn along it. A hidden one leaves its line alone.
        self.assertEqual(list(rows[1]["lines"]),["hidden","auto-0"])
        self.assertEqual(list(rows[2]["lines"]),list(drawn))
        cases = json.loads(files["hypotheses"])["cases"]
        rule, = cases["main"]["assignments"]
        self.assertEqual((rule["frame"],rule["line"],rule["between"]),(1,"auto-0",["start","v1"]))
        self.assertNotIn("assignments",cases["other"])
        # A later run that sees nothing takes its lines back.
        files,_ = add_lines(files,{1:[]},visits=[["start","v1","end"]]*3,case="main")
        self.assertEqual(list(json.loads(files["observations"])["observations"][1]["lines"]),["hidden"])
        self.assertEqual(json.loads(files["hypotheses"])["cases"]["main"]["assignments"],[])

    def test_strands_round_an_arm_are_left_to_the_marked_wrap(self):
        routes = [["CW","L7","elbow","Y0","R7","Y0"],["CW","bend","R7","Y0"],["CW","bend","elbow","Y0"]]
        self.assertEqual(wrapped(routes,{"elbow":{}},{"bend":[]}),[{1},set(),{0}])

    def test_a_loop_along_a_forearm_and_back_is_skin_not_string(self):
        joints = np.zeros((17,2))
        joints[[7,9]] = (100,200),(300,200)
        back = np.array([[300,205],[110,205],[110,195],[300,195.]])
        self.assertGreater(trace.doubled(back,joints,500),trace.FOLD)
        self.assertEqual(trace.doubled(back+(0,100),joints,500),0)
        # A loop that hangs in front of it from elsewhere turns at the other end.
        self.assertEqual(trace.doubled((400,400)-back,joints,500),0)
        self.assertEqual(trace.doubled(np.array([[90,205],[310,205.]]),joints,500),0)
        self.assertEqual(trace.skin({3:.01,4:0.,5:.02,6:.2,7:.01,8:.03,9:0.,12:.05}),{5,6,7,8})

    def test_redrawn_whole_strands_enter_exposures_judged_to_be_empty(self):
        found = {1:[Course(row(),0,True)]}
        for redraw in (False,True):
            files,summary = add_lines(self.files("not_visible"),found,redraw=redraw,visits=[["start","end"]]*3,case="main")
            self.assertEqual(json.loads(files["observations"])["observations"][1]["status"],
                             "partial" if redraw else "not_visible")
            self.assertEqual(summary["lines"],int(redraw))

    def test_judged_exposures_are_left_alone(self):
        for files in (self.files("visible"),self.files("not_visible"),self.files(paired=[[0,2]])):
            out = self.write(files,{1:[piece(row())]})
            self.assertEqual(out.observations["observations"][1]["lines"],{})
            self.assertEqual(out.summary["lines"],0)

    def test_two_cords_are_assigned_and_a_second_run_replaces_the_first(self):
        first = self.write(self.files(tracks=2),{1:[piece(row(),cord=1)],2:[piece(row())]})
        for case in first.hypotheses["cases"].values():
            self.assertEqual([(r["frame"],r["line"],r["cord"]) for r in case["assignments"]],
                             [(1,"auto-0",1),(2,"auto-0",0)])
        rules = first.constraints | dict(lines=[dict(frame=1,line="auto-0",use="review")])
        again = self.write(dict(first.files,constraints=json.dumps(rules).encode()),{1:[]})
        self.assertEqual(again.observations["observations"][1]["lines"],{})
        self.assertEqual(again.constraints["lines"],[])
        self.assertEqual([r["frame"] for r in again.hypotheses["cases"]["main"]["assignments"]],[2])


if __name__ == "__main__":
    unittest.main()
