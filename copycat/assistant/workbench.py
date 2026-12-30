"""The closed set of actions the model may take on one video. Nothing here runs commands or leaves `folder`."""
import base64
import json
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field, TypeAdapter

from copycat.analysis.draft import Reading, validate_ledger
from copycat.analysis.sampling import open_video
from copycat.assistant import guide
from copycat.motion import MotionFile, Record, motion_json

MAX_FRAMES = 900
IMAGE_EDGE = 1280
MAX_RESULT = 60_000


class ViewFrames(Record):
    """See source frames as images, in decoded orientation. Each image is preceded by its frame number, time and
    the formula that maps image pixels back to analysis pixels. All coordinates you save must be analysis pixels.
    Crop to a hand or yo-yo to enlarge it."""
    frames: list[int] = Field(min_length=1, max_length=8)
    crop: tuple[int, int, int, int] | None = Field(None, description="x, y, width, height in analysis pixels")
    overlay: Literal["none", "candidates", "solution"] = Field("none", description=(
        "candidates marks tracked balls and grips. solution draws your observed lines in yellow and the solved "
        "string in orange (cord 0) and teal (cord 1)."))


class InspectCandidates(Record):
    """Read the estimated ball, grip and counterweight tracks and two-cup axis candidates for a frame window.
    Without a window, returns only the review queue and the list of distinct exposures."""
    start: int | None = None
    end: int | None = Field(None, description="Inclusive")


class ReadGuide(Record):
    """Read a page of the analysis reference, or one section of it by its exact heading."""
    page: Literal[guide.PAGES]
    section: str | None = None


class GetSchema(Record):
    """Get the JSON Schema of one calibration layer."""
    layer: Literal["observations", "hypotheses", "constraints"]


class SaveObservations(Record):
    """Replace the observation rows of the given frames. Other rows are kept. Every frame must stop being pending
    before solving."""
    rows: list[Reading] = []
    fill_remaining: Literal["uncertain"] | None = Field(
        None, description="Set every frame that is still pending to uncertain, with no lines")


class SaveProject(Record):
    """Replace hypotheses.json and constraints.json completely, then validate the project."""
    hypotheses: dict[str, Any]
    constraints: dict[str, Any]


class PointerEdit(Record):
    path: str = Field(pattern="^/", description="JSON Pointer, e.g. /tracks/0/timeline/events/2/frame. "
                                              "A final - appends to an array")
    op: Literal["set", "remove"] = "set"
    value: Any = None


class EditProject(Record):
    """Change parts of a saved layer without sending it all again, then validate the project."""
    layer: Literal["hypotheses", "constraints"]
    edits: list[PointerEdit] = Field(min_length=1)


class Solve(Record):
    """Solve the saved project into a 3D replay, validate it and review it against the source video."""
    hypothesis: str | None = Field(None, description="Case name. Defaults to selected")
    at: list[float] = Field([], max_length=12, description="Extra seconds to check between source frames")


class InspectMotion(Record):
    """Read solved frames from the latest replay."""
    start: int
    end: int = Field(description="Inclusive, at most 20 frames after start")
    fields: list[Literal["balls", "axes", "strings", "fingers", "phase", "wound", "unresolved", "L", "R", "body",
                         "weight", "weightConfidence", "confidence"]] = ["balls", "strings", "phase", "unresolved"]


class Finish(Record):
    """Deliver a solved replay to the person and end the work."""
    attempt: int = Field(description="Number of the solve to deliver")
    summary: str = Field(min_length=1, max_length=1500, description=(
        "For the person, in their language and in plain words: what the replay shows, what was inferred and "
        "what remains uncertain"))


TOOLS = dict(view_frames=ViewFrames, inspect_candidates=InspectCandidates, read_guide=ReadGuide,
             get_schema=GetSchema, save_observations=SaveObservations, save_project=SaveProject,
             edit_project=EditProject, solve=Solve, inspect_motion=InspectMotion, finish=Finish)


def definitions():
    """Streamed tool inputs arrive unvalidated, so Workbench.call checks them against the same models."""
    result = []
    for name, model in TOOLS.items():
        schema = model.model_json_schema()
        description = " ".join(schema.pop("description").split())
        result.append(dict(name=name, description=description, input_schema=schema, eager_input_streaming=True))
    return result


def compact(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if len(text) > MAX_RESULT:
        raise ValueError(f"The result has {len(text)} characters, over the {MAX_RESULT} limit. Ask for a smaller window")
    return text


def apply_edit(data, edit):
    parts = [p.replace("~1", "/").replace("~0", "~") for p in edit.path[1:].split("/")]
    target = data
    try:
        for part in parts[:-1]:
            target = target[int(part)] if isinstance(target, list) else target[part]
        last = parts[-1]
        if isinstance(target, list):
            if last == "-" and edit.op == "set":
                target.append(edit.value)
                return
            last = int(last)
            target[last]    # Refuse to invent array positions.
        elif not isinstance(target, dict):
            raise KeyError(last)
        if edit.op == "remove":
            del target[last]
        else:
            target[last] = edit.value
    except (KeyError, IndexError, ValueError) as error:
        raise ValueError(f"No such place {edit.path}") from error


def head(rows, n=20):
    return dict(count=len(rows), first=rows[:n]) if len(rows) > n else rows


def findings(report):
    """The parts of a review report that call for a decision. Full reports run to megabytes."""
    sub, drawn = report["subframes"], report["ballSurface"]
    keys = ("coverage", "meanWorstEdgePx", "minArmClearanceMm", "minCordTorsoClearanceMm", "minCordNeckClearanceMm",
            "minCordHeadClearanceMm", "minBallHeadClearanceMm", "minCordLowerBodyClearanceMm", "interlockGaps",
            "crossMountRuns", "ballSweep", "weightTrack")
    result = {k: report[k] for k in keys if report.get(k) is not None}
    result.update(
        failedFrames=head(report["failed"]),
        supportMismatches=head(report["supportAudit"]["mismatches"], 8),
        weakestImageSupport=[dict(frame=r["frame"], weakRunPx=r["weakRunPx"]) for r in report["reviewQueue"][:10]],
        fingerPenetrationFrames=head(report["penetrationReview"]), handShellFrames=head(report["handShellReview"]),
        handPairFrames=head(report["handPairReview"]), armTorsoFrames=head(report["armTorsoReview"]),
        lowerBodyFrames=head(report["lowerBodyReview"]),
        armCollisionFrames=head([r["frame"] for r in report["sourceFrames"] if r["armClearanceMm"] < 0]),
        betweenFrames=dict(penetrations=head(sub["penetrations"], 6), minArmClearanceMm=sub["minArmClearanceMm"],
                           transitionReview=head(sub["transitionReview"], 6)),
        drawnString=dict(penetrations=head(drawn["penetrations"], 6), shellFailedSeconds=head(drawn["failedSeconds"]),
                         torsoFailedSeconds=head(drawn["torsoFailedSeconds"])),
        contactEvents=[{k: e.get(k) for k in ("frame", "action", "digit", "cord", "role")}
                       for e in report["fingerTimeline"]["events"]][:60],
        unresolvedMm=[r.get("unresolvedMm") for r in report["ropes"]],
        axles=[dict(ball=a["ball"], mismatchedFrames=head(a["mismatchedFrames"]),
                    cupReviewFrames=head(a["cupProjection"]["reviewFrames"])) for a in report["axles"]],
        straight={k: v for k, v in report["straight"].items() if k != "review"})
    return result


class Workbench:
    def __init__(self, video, division, folder, report=lambda n: None):
        from copycat.analysis.observe import prepare
        with open_video(video) as (plan, _):
            if plan.count > MAX_FRAMES:
                raise ValueError("AI 精修支持 30 秒以内的视频，请先截取要分析的招式")
        self.video, self.division, self.folder = video, division, folder
        self.pixels = prepare(video, folder/"frames", division=division, report=report)

        def layer(name):
            return json.loads((folder/"frames"/(name+".json")).read_bytes())
        self.ledger, self.candidates, self.cups = map(layer, ("observations", "candidates", "cups"))
        self.count = len(self.ledger["observations"])
        self.source = dict(hypotheses=None, constraints=None)
        self.attempts = []
        self.delivered = None

    def overview(self):
        """A dated contact sheet, so that the first request already shows the whole clip."""
        exposures = sorted(set(self.candidates["exposureFrames"]))
        picks = [exposures[i] for i in np.unique(np.linspace(0, len(exposures)-1, 20).round().astype(int))]
        tiles = []
        for i in picks:
            image = self.image(i)
            scale = 300/max(image.shape[:2])
            tile = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (62, 22), (0, 0, 0), -1)
            cv2.putText(tile, str(i), (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        columns = 4 if tiles[0].shape[1] > tiles[0].shape[0] else 7
        tiles += [np.zeros_like(tiles[0])]*(-len(tiles) % columns)
        sheet = np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0, len(tiles), columns)])
        height, width = self.image(0).shape[:2]
        text = (f"Division {self.division}. {self.count} sampled frames, 0 to {self.count-1}, at "
                f"{self.ledger['fps']:g} fps. Analysis pixels are {width} x {height}. "
                f"Overview, labelled with frame numbers:")
        return [dict(type="text", text=text), self.block(sheet)]

    def image(self, index):
        image = cv2.imdecode(np.fromfile(self.folder/"frames"/f"{index:05d}.png", np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"frame {index}")
        return image

    @staticmethod
    def block(image):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise OSError("JPEG")
        return dict(type="image", source=dict(type="base64", media_type="image/jpeg",
                                              data=base64.b64encode(data.tobytes()).decode()))

    def call(self, name, arguments):
        """Validate and run one tool. ValueError carries a message the model can act on."""
        if name not in TOOLS:
            raise ValueError(f"Unknown tool {name}")
        return getattr(self, name)(TOOLS[name].model_validate(arguments))

    def window(self, start, end, limit):
        if not 0 <= start <= end < self.count:
            raise ValueError(f"Frames run from 0 to {self.count-1}")
        if end-start >= limit:
            raise ValueError(f"Ask for at most {limit} frames at once")
        return slice(start, end+1)

    def view_frames(self, args):
        content = []
        for i in args.frames:
            self.window(i, i, 1)
            image = self.image(i)
            if args.overlay != "none":
                image = self.draw(image, i, args.overlay)
            height, width = image.shape[:2]
            x, y, w, h = args.crop or (0, 0, width, height)
            if min(x, y) < 0 or min(w, h) < 16 or x+w > width or y+h > height:
                raise ValueError(f"The crop must lie inside {width} x {height} and be at least 16 pixels wide and high")
            scale = min(IMAGE_EDGE/max(w, h), 6.) if args.crop else 1.
            tile = image[y:y+h, x:x+w]
            if scale != 1:
                tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            mapping = (f"analysis x = {x} + image x / {scale:.4f}, analysis y = {y} + image y / {scale:.4f}"
                       if args.crop else "image pixels are analysis pixels")
            content += [dict(type="text", text=f"Frame {i}, {i/self.ledger['fps']:.3f} s; {mapping}"), self.block(tile)]
        return content

    def draw(self, image, i, overlay):
        image = image.copy()

        def line(points, color):
            cv2.polylines(image, [np.rint(np.asarray(points)*16).astype(np.int32)], False, color, 1, cv2.LINE_AA, 4)

        def mark(x, y, label, color):
            center = (round(x), round(y))
            cv2.circle(image, center, 5, color, 1, cv2.LINE_AA)
            cv2.putText(image, label, (center[0]+7, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
        if overlay == "candidates":
            for track in self.candidates["tracks"]:
                x, y, score = track["samples"][i]
                mark(x, y, f"Y{track['ball']} {score:.2f}", (80, 230, 255))
            _, rx, ry, lx, ly = self.candidates["grips"][i]
            for x, y, name in zip((rx, lx), (ry, ly), self.candidates["gripJoints"]):
                mark(x, y, name, (120, 255, 120))
            if "weight" in self.candidates:
                x, y, score = self.candidates["weight"][i]
                mark(x, y, f"CW {score:.2f}", (255, 160, 255))
            return image
        from copycat.checks.linecheck import projection
        attempt = self.latest()
        for points in self.ledger["observations"][i]["lines"].values():
            line(points, (0, 255, 255))
        for k, track in enumerate(attempt["plan"].tracks):
            center = np.asarray(track["ball"][i][:2])
            line(projection(attempt["frames"][i], center, attempt["plan"]["pixelsPerMeter"], k),
                 (0, 140, 255) if k == 0 else (200, 200, 0))
        return image

    def latest(self):
        if not self.attempts:
            raise ValueError("Nothing has been solved yet. Call solve first")
        return self.attempts[-1]

    def inspect_candidates(self, args):
        data = self.candidates
        if (args.start is None) != (args.end is None):
            raise ValueError("Give both start and end, or neither")
        if args.start is None:
            queue = data["reviewQueue"]
            return compact(dict(gripJoints=data["gripJoints"], reviewQueue=queue[:150], reviewQueueLength=len(queue),
                                repeatedFrames=[i for i, first in enumerate(data["exposureFrames"]) if i != first]))
        section = self.window(args.start, args.end, 60)
        return compact([dict(frame=i, exposure=data["exposureFrames"][i],
                             balls=[t["samples"][i] for t in data["tracks"]], grips=data["grips"][i][1:],
                             gripConfidence=data["gripConfidence"][i],
                             **({"weight": data["weight"][i]} if "weight" in data else {}),
                             cups=[c for c in self.cups["samples"] if c["frame"] == i])
                        for i in range(section.start, section.stop)])

    def read_guide(self, args):
        return guide.page(args.page, args.section)

    def get_schema(self, args):
        from copycat.analysis.project import Project
        return compact(TypeAdapter(Project.model_fields[args.layer].annotation).json_schema())

    def save_observations(self, args):
        if not args.rows and not args.fill_remaining:
            raise ValueError("Give rows, fill_remaining or both")
        rows = list(self.ledger["observations"])
        for row in args.rows:
            self.window(row.frame, row.frame, 1)
            rows[row.frame] = row.model_dump(mode="json", exclude_none=True)
        if args.fill_remaining:
            rows = [dict(r, status=args.fill_remaining) if r["status"] == "pending" else r for r in rows]
        updated = dict(self.ledger, observations=rows)
        validate_ledger(updated)
        self.ledger = updated
        counts = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0)+1
        result = dict(saved=len(args.rows), status=counts,
                      pending=head([r["frame"] for r in rows if r["status"] == "pending"]))
        return compact(dict(result, project=self.check()) if self.source["hypotheses"] else result)

    def save_project(self, args):
        self.source = dict(hypotheses=args.hypotheses, constraints=args.constraints)
        return compact(self.check())

    def edit_project(self, args):
        if self.source[args.layer] is None:
            raise ValueError("Call save_project first")
        updated = json.loads(json.dumps(self.source[args.layer]))
        for edit in args.edits:
            apply_edit(updated, edit)
        self.source[args.layer] = updated
        return compact(self.check())

    def files(self):
        """Serialise the layers together, so the hypotheses always quote the observations they were saved with."""
        import hashlib
        if self.source["hypotheses"] is None:
            raise ValueError("Call save_project first")

        def encode(data):
            return json.dumps(data, ensure_ascii=False).encode()
        files = dict(observations=encode(self.ledger), constraints=encode(self.source["constraints"]))
        source = dict(self.source["hypotheses"], version="yoyo-calibration/2", division=self.division,
                      observationsSha256=hashlib.sha256(files["observations"]).hexdigest())
        files["hypotheses"] = encode(source)
        if source.get("takeCandidates"):
            files["candidates"] = encode(self.candidates)
        return files

    def check(self):
        """The layers stay saved when invalid, so that the model can correct them with edit_project."""
        from copycat.analysis.project import resolve
        try:
            _, plan = resolve(self.files())
            plan.check_timeline(self.pixels.plan)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            return dict(saved=True, valid=False, error=str(error)[:4000] or type(error).__name__)
        return dict(saved=True, valid=True, hypothesis=plan.provenance["hypothesis"],
                    interlockGaps=plan.interlock_gaps(), crossMountRuns=plan.cross_mount_runs)

    def solve(self, args):
        from copycat.analysis.analyze import calibrated
        from copycat.analysis.calibration import lookup
        from copycat.analysis.project import write_project
        from copycat.checks.review import compare
        folder = self.folder/f"solve-{len(list(self.folder.glob('solve-*')))+1}"
        folder.mkdir()
        write_project(folder/"project", self.files())
        plan = lookup(self.video, self.division, folder/"project", hypothesis=args.hypothesis)
        plan.check_timeline(self.pixels.plan)
        motion = folder/"motion.json"
        motion.write_text(motion_json(calibrated(self.pixels, self.division, plan)), encoding="utf8")
        clip = MotionFile.model_validate_json(motion.read_bytes()).expanded
        compare(self.video, motion, report=folder/"review.json", substeps=4, at=args.at or None,
                calibration=folder/"project", hypothesis=args.hypothesis)
        report = json.loads((folder/"review.json").read_bytes())
        self.attempts.append(dict(clip=clip, plan=plan, frames=clip.model_dump()["frames"]))
        return compact(dict(attempt=len(self.attempts), hypothesis=plan.provenance["hypothesis"], structure="passed",
                            findings=findings(report)))

    def inspect_motion(self, args):
        from copycat.editing import inspect_frames
        clip = self.latest()["clip"]
        self.window(args.start, args.end, 21)
        return compact(inspect_frames(clip, f"{args.start}:{args.end}", None, ",".join(args.fields)))

    def finish(self, args):
        if not 1 <= args.attempt <= len(self.attempts):
            raise ValueError(f"There are {len(self.attempts)} solved attempts, numbered from 1")
        self.delivered = dict(clip=self.attempts[args.attempt-1]["clip"], summary=args.summary, complete=True)
        return "Delivered"
