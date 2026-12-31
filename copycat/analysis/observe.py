"""Extract the analysis raster and optionally save separate unverified pixel tracks."""
import json

import cv2

from copycat.analysis.sampling import open_video
from copycat.assets import digest as file_digest
from copycat.analysis.cups import cup_pair
from copycat.motion import DIVISIONS, RIG


def confirmed(ledger, digest):
    """Ball and counterweight centres a person or agent has marked on this very video."""
    from copycat.analysis.draft import validate_ledger
    data = json.loads(ledger.read_text(encoding="utf8"))
    validate_ledger(data)
    if data["sha256"] != digest:
        raise ValueError("标记点属于另一段原片，摘要不一致")
    marks = [(row["frame"],(row.get("balls") or [None])[0],row.get("weight")) for row in data["observations"]]
    marks = [row for row in marks if row[1] or row[2]]
    if not marks:
        raise ValueError("观测表中没有标记球或配重")
    return data["observations"],marks


def prepare(video, output, *, division=None, marks=None):
    rows = []

    def save(i, image):
        name = output/f"{i:05d}.png"
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise OSError(name)
        name.write_bytes(png.tobytes())
        rows.append(dict(frame=i, status="pending", lines={}))

    digest = file_digest(video)
    if marks is not None:
        if division is None or not DIVISIONS[division]["counterweight"]:
            raise ValueError("--marks 仅用于配重组的候选，请同时指定 --candidates 和该组别")
        reviewed,marks = confirmed(marks,digest)
    output.mkdir(parents=True, exist_ok=False)
    if division is not None:
        from copycat.analysis.analyze import annotation_candidates, extract_pixels
        data = extract_pixels(video,division,save_frame=save,marks=marks)
        plan = data.plan
        draft = dict(sha256=digest, fps=plan.fps, **annotation_candidates(data,division))
        (output/"candidates.json").write_text(json.dumps(draft,allow_nan=False),encoding="utf8")
        pairs = []
        with open_video(video) as (_, images):
            for i, (im, span) in enumerate(zip(images, data.spans, strict=True)):
                if draft["exposureFrames"][i] != i:
                    continue
                for track in draft["tracks"]:
                    pair = cup_pair(im, track["samples"][i], division, span / RIG["shoulders"])
                    if pair:
                        pairs.append(dict(ball=track["ball"], frame=i, **pair))
        evidence = dict(sha256=digest, fps=plan.fps, division=division, samples=pairs)
        (output/"cups.json").write_text(json.dumps(evidence,allow_nan=False),encoding="utf8")
        print(f"双杯投影候选 {len(pairs)} 条逐球记录，须结合原片确认轴向与倾角")
        print(f"候选待复核，优先检查 {len(draft['reviewQueue'])} 个独立曝光")
    else:
        with open_video(video) as (plan, samples):
            for i, image in enumerate(samples):
                save(i,image)
    if marks is not None:
        rows = reviewed
    spec = dict(sha256=digest, fps=plan.fps, observations=rows)
    (output/"observations.json").write_text(json.dumps(spec, indent=2), encoding="utf8")
    print(f"{len(rows)} frames, stride {plan.stride}, {plan.fps:g} fps")
