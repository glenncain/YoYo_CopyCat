"""Correcting fingers and timing from string-like lines, and keeping the best supported version."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from copycat.analysis import refine
from copycat.analysis.refine import GRASPS, Grasp, Hands, Lines, Visit
from copycat.checks.linecheck import project_points
from copycat.motion import one_contact_change

SCALE = 500.
BALL = np.array([330.,420.])


def finger(hand, joint=7, along=.12):
    return dict(type="support",joint=f"{hand}{joint}",along=along,side="auto",layer=0,evidence="测试")


def frame():
    """Two open hands above a yo-yo, the counterweight to the side."""
    def hand(x, side):
        fan = [[x,.3,0.]]+[[x+side*(.05*f-.1),.3+.03*(j+1)-.15*(f==0),0.] for f in range(5) for j in range(4)]
        return [list(map(float,p)) for p in fan]
    return dict(L=hand(.25,1),R=hand(-.25,-1),balls=[[0.,-.2,0.]],weight=[-.4,0.,0.],strings=[["CW","Y0"]])


def row(*nodes):
    return [Visit(name,node) for name,node in nodes]


CW,END = ("cw","CW"),("end","Y0")
RIGHT,LEFT = ("r",finger("R")),("l",finger("L"))


def seen(f, nodes):
    return project_points(np.array([refine._place(f,n) for n in nodes]),f["balls"][0],BALL,SCALE)


def drawn(points):
    return Lines.of([SimpleNamespace(points=np.array([p,q]),string=1.) for p,q in zip(points,points[1:])],SCALE)


def marks(f):
    """Pose landmarks that agree with the solved hands."""
    out = np.zeros((133,2))
    for hand,first in refine.HANDS.items():
        out[first:first+21] = project_points(np.array(f[hand]),f["balls"][0],BALL,SCALE)
    return out


class Routes(unittest.TestCase):
    def test_routes_survive_expansion(self):
        routes = [dict(startFrame=0,ids=["cw","end"],nodes=["CW","Y0"]),
                  dict(startFrame=3,ids=["cw","r","end"],nodes=["CW",finger("R"),"J","Y0"])]
        rows = refine.expand(routes,6)
        self.assertEqual(len(rows),6)
        self.assertEqual(rows[3][2].before,("J",))
        self.assertEqual(refine.compress(rows),routes)

    def test_simultaneous_changes_are_spread_over_exposures(self):
        rows = [row(CW,RIGHT,END)]*3+[row(CW,LEFT,END)]*3
        made = refine.connect(rows,[frame()]*6,2.)
        for a,b in zip(made,made[1:]):
            self.assertTrue(one_contact_change([v.node for v in a],[v.node for v in b]))
            self.assertEqual((b[0].node,b[-1].node),("CW","Y0"))
        self.assertEqual(made[-1],rows[-1])

    def test_a_contact_that_goes_on_keeps_its_id(self):
        rows = [row(CW,RIGHT,END),row(CW,("other",finger("R")),END),row(CW,("other",finger("R")),("cw2",finger("L")),END)]
        made,names = refine.rename(rows)
        self.assertEqual([v.id for v in made[2]],["cw","r","cw2","end"])
        self.assertEqual(names[2]["other"],"r")


class Timing(unittest.TestCase):
    def test_a_pickup_moves_to_where_the_picture_shows_it(self):
        f,rows = frame(),[row(CW,RIGHT,END)]*10+[row(CW,RIGHT,LEFT,END)]*10
        true = [["CW",finger("R"),"Y0"]]*7+[["CW",finger("R"),finger("L"),"Y0"]]*13
        lines = [drawn(seen(f,nodes)) for nodes in true]
        made = refine.retime(rows,[f]*20,lines,[BALL]*20,SCALE,3.)
        self.assertEqual([len(r) for r in made],[3]*7+[4]*13)
        # Without string for the longer way, or where it did not work before, nothing moves.
        self.assertEqual(refine.retime(rows,[f]*20,lines,[BALL]*20,SCALE,.1),rows)
        self.assertEqual(refine.retime(rows,[f]*20,lines,[BALL]*20,SCALE,3.,{9})[:10],rows[:10])
        self.assertEqual(refine.retime(rows,[f]*20,[None]*20,[BALL]*20,SCALE,3.),rows)


class Fingers(unittest.TestCase):
    def hands(self, *nodes):
        f = frame()
        return [Hands(f,row(CW,RIGHT,LEFT,END),marks(f),BALL,SCALE,drawn(seen(f,nodes)) if nodes else None)]*12

    def test_finds_two_fingers_that_spread_the_string(self):
        chosen = refine.choose_fingers(self.hands("CW",finger("R"),finger("L",3,0),finger("L",19,0),"Y0"),3.)
        self.assertEqual({r[2] for r in chosen},{Grasp(1,4)})
        self.assertEqual({r[1] for r in chosen},{Grasp(0,0)})

    def test_keeps_the_finger_without_evidence_or_string(self):
        nodes = "CW",finger("R"),finger("L",3,0),finger("L",19,0),"Y0"
        for hands,closed in ((self.hands(),()),(self.hands(*nodes),range(12))):
            chosen = refine.choose_fingers(hands,3.,closed)
            self.assertEqual({g for r in chosen for g in r},{GRASPS[0]})
        for hand,grasps in zip(self.hands(*nodes),refine.choose_fingers(self.hands(*nodes),.1)):
            self.assertLessEqual(hand.needs(grasps),hand.needs([GRASPS[0]]*4)+1e-9)

    def test_contacts_of_a_grasp(self):
        visit = Visit("l",finger("L"),("J",))
        for grasp,joints in (((0,0),["L7"]),((2,2),["L11"]),((1,0),["L3","L7"]),((0,4),["L7","L19"]),((1,4),["L3","L19"])):
            held = refine.hold(visit,Grasp(*grasp))
            self.assertEqual([v.node["joint"] for v in held],joints)
            self.assertEqual([v.before for v in held],[("J",)]+[()]*(len(held)-1))
            self.assertEqual(len({v.id for v in held}),len(held))


class Layers(unittest.TestCase):
    def files(self, line):
        table = dict(observations=[dict(frame=i,status="partial",lines={line:[[0,0],[1,1]]}) for i in range(4)])
        case = dict(evidence="测试",assignments=[dict(frame=i,line=line,between=["r","end"]) for i in range(4)])
        source = dict(observationsSha256="",cases=dict(main=case),tracks=[dict(routes=[])])
        rules = dict(tracks=[dict(straightSpans=[dict(start=0,end=3,between=["r","end"],evidence="测试")])])
        return {k:json.dumps(v).encode() for k,v in (("observations",table),("hypotheses",source),("constraints",rules))}

    def test_marks_follow_the_version_and_go_with_a_changed_span(self):
        one,two = row(CW,RIGHT,END),row(CW,RIGHT,LEFT,END)
        made = refine.write([self.files("a"),self.files("b")],"main",[one,one,two,one],[0,1,1,0],[True,True,False,True])
        table,source,rules = (json.loads(made[k]) for k in ("observations","hypotheses","constraints"))
        self.assertEqual([list(r["lines"]) for r in table["observations"]],[["a"],["b"],[],["a"]])
        self.assertEqual(table["observations"][2]["status"],"uncertain")
        self.assertEqual([(a["frame"],a["line"]) for a in source["cases"]["main"]["assignments"]],[(0,"a"),(1,"b"),(3,"a")])
        self.assertEqual([(s["start"],s["end"]) for s in rules["tracks"][0]["straightSpans"]],[(0,0),(1,1),(3,3)])
        self.assertEqual([r["startFrame"] for r in source["tracks"][0]["routes"]],[0,2,3])

    def test_each_exposure_comes_from_the_version_the_picture_supports(self):
        # The picture shows the first version, then a string round the right hand.
        f,count = frame(),20
        paths = ["CW","Y0"],["CW","R7","Y0"]
        clips = [[SimpleNamespace(model_dump=lambda path=path:dict(f,strings=[path]))]*count for path in paths]
        shown = [[SimpleNamespace(points=p,string=1.) for p in self.parts(f,paths[i >= 10])] for i in range(count)]
        routes = [[dict(startFrame=0,ids=["cw","end"],nodes=paths[0])],[dict(startFrame=0,ids=["cw","r","end"],nodes=paths[1])]]
        class Spec(dict):
            axes,ropes,provenance = [0]*count,[dict(ball=[BALL]*count,cordLength=1.2)],dict(hypothesis="main")
        with (patch.object(refine,"lookup",return_value=Spec(pixelsPerMeter=SCALE)),
              patch.object(refine,"sources",side_effect=[0,1]),
              patch.object(refine,"string_lines",return_value=(None,shown,None)),
              patch.object(refine,"resolve",side_effect=[({"tracks":[dict(routes=r)]},None) for r in (*routes,[])]),
              patch.object(refine,"write") as write):
            bases = [SimpleNamespace(division="5A",frames=clip) for clip in clips]
            _,summary = refine.choose_project(None,[None]*2,"5A",bases)
        self.assertEqual(write.call_args.args[3],[0]*10+[1]*10)
        self.assertEqual(summary,dict(frames=[10,10]))

    def parts(self, f, path):
        points = project_points(np.array([refine.anchor(f,k) for k in path]),f["balls"][0],BALL,SCALE)
        return [np.array(pair) for pair in zip(points,points[1:])]

    def test_other_divisions_are_refused(self):
        with self.assertRaisesRegex(ValueError,"5A"):
            refine._single(None,[],"1A")


if __name__ == "__main__":
    unittest.main()
