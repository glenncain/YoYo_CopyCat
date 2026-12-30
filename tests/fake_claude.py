"""A local stand-in for the Messages API. It streams scripted turns through the real SDK."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import numpy as np

from copycat.analysis.analyze import PixelTracks
from copycat.analysis.sampling import open_video
from copycat.motion import MotionFile, ROOT


def call(name, **arguments):
    return dict(type="tool_use", name=name, input=arguments)


class FakeClaude:
    """`script` maps a request number to blocks, or to (status, error message)."""
    def __init__(self, script, tokens=1000):
        self.script, self.tokens, self.requests, self.keys = script, tokens, [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, kind, body):
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                fake.keys.append(self.headers["authorization"].removeprefix("Bearer "))
                if fake.keys[-1] == "sk-bad-key-000000":
                    return self.fail(401, "invalid x-api-key")
                model = self.path.split("/")[-1].split("?")[0]
                self.reply(200, "application/json", json.dumps(dict(
                    id=model, type="model", display_name=model, created_at="2026-01-01T00:00:00Z")).encode())

            def fail(self, status, message):
                kind = {401: "authentication_error", 400: "invalid_request_error"}.get(status, "api_error")
                self.reply(status, "application/json", json.dumps(dict(
                    type="error", error=dict(type=kind, message=message))).encode())

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                fake.requests.append(request)
                answer = fake.script(len(fake.requests)-1, request)
                if isinstance(answer, tuple):
                    return self.fail(*answer)
                self.reply(200, "text/event-stream", fake.stream(answer, request["model"]))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def stream(self, blocks, model):
        n = len(self.requests)
        usage = dict(input_tokens=self.tokens, output_tokens=0, cache_creation_input_tokens=0,
                     cache_read_input_tokens=0)
        events = [dict(type="message_start", message=dict(id=f"msg_{n}", type="message", role="assistant", content=[],
                       model=model, stop_reason=None, stop_sequence=None, usage=usage))]
        for i, block in enumerate(blocks):
            if block["type"] == "tool_use":
                start = dict(block, id=f"toolu_{n}_{i}", input={})
                delta = dict(type="input_json_delta", partial_json=json.dumps(block["input"], ensure_ascii=False))
            else:
                start, delta = dict(type="text", text=""), dict(type="text_delta", text=block["text"])
            events += [dict(type="content_block_start", index=i, content_block=start),
                       dict(type="content_block_delta", index=i, delta=delta),
                       dict(type="content_block_stop", index=i)]
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        events += [dict(type="message_delta", delta=dict(stop_reason=stop, stop_sequence=None),
                        usage=dict(output_tokens=self.tokens)), dict(type="message_stop")]
        return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def sample_pixels(division):
    """Replace neural tracking with the shipped replay seen by its own calibrated camera."""
    from copycat.analysis.calibration import lookup
    video = ROOT/f"resources/examples/{division}.mp4"
    clip = MotionFile.model_validate_json(video.with_suffix(".json").read_bytes()).expanded
    marks = lookup(video, division)
    ppm = marks["pixelsPerMeter"]
    balls = np.array([[t["ball"][i][:2] for t in marks.tracks] for i in range(len(clip.frames))], float)
    points = np.zeros((len(clip.frames), 133, 2))
    for i, frame in enumerate(clip.frames):
        origin = balls[i, 0]-np.array(frame.balls[0][:2])*[ppm, -ppm]
        for base, rows in ((0, frame.body[:17]), (91, frame.L), (112, frame.R)):
            points[i, base:base+len(rows)] = origin+np.array(rows)[:, :2]*[ppm, -ppm]
    count = len(clip.frames)

    def extract(file, division, report=lambda n: None, *, spec_marks=None, save_frame=None):
        with open_video(file) as (plan, images):
            for i, image in enumerate(images):
                save_frame(i, image)
        report(89)
        paths = [(balls[:, k], np.full(count, .9)) for k in range(balls.shape[1])]
        return PixelTracks(plan, points, np.ones((count, 133)), [plan.time(i) for i in range(count)],
                           np.full(count, ppm*.395), paths, clip.frames[0].strings[0][0][0],
                           [{} for _ in range(count)], list(range(count)))
    return video, extract
