# YoYo CopyCat

English | [简体中文](README_zh.md)

Turn a yo-yo practice video into a 3D replay you can rotate, slow down and compare frame by frame. Supports 1A–5A. Analysis and storage stay on your machine.

![Hajime Sakauchi demo (2A) in the workbench](docs/demo.gif)

## Features

- **String motion through occlusion**. When a strand disappears briefly, changes direction abruptly or intersects the body, the [solver](docs/development.md#绳路因子图) can adjust free string points across three frames together. Each frame keeps its own exposed length budget and fixed contacts.
- **Arm and hand clearance**. The solver checks both arms against the turning torso and adjusts palm orientation during paired wrist wraps. For calibrated single strings, it can reroute free segments around the body even when the string already meets its length target. The [diagnostic report](skills/yoyo-analysis/references/DIAGNOSTICS.md#身体绕行) flags possible intersections between hands at source frames and during playback.
- **Leg passes**. The [playback checks](skills/yoyo-analysis/references/DIAGNOSTICS.md#身体绕行) flag a string that jumps across a leg between two clear samples. For offstring releases, you can [mark the loose tip's depth](skills/yoyo-analysis/references/CALIBRATION.md#自由端) independently of the hand.
- **Flat play plane**. For front-style single yo-yo tricks, a calibration can keep the hands, yo-yo, axle and string on [one upright plane](skills/yoyo-analysis/references/CALIBRATION.md#正面动作平面) in front of the chest. Strands around the arms or body keep their own depth.
- **Body proportions**. Shoulders, arms, trunk, legs and head are [measured from each performer](skills/yoyo-analysis/references/CALIBRATION.md#体型与平面深度), so elbows and feet land where the video shows them.
- **String tension**. The pull in each strand is [worked out from how the yo-yo and counterweight move](docs/rope-reconstruction.md#拉力), shown in newtons and by colour. Strands without load fall and trail.
- **Automatic string tracing**. For calibrated clips, [`trace`](skills/yoyo-analysis/references/LINE_EVIDENCE.md#自动描线) follows the visible string in every frame along an earlier replay, leaves out anything it cannot confirm, and writes the lines into a new calibration for a closer second pass. In 5A it simulates the whole string with its weight and fixed length, so thrown loops are followed and string behind an arm goes on from how it lay. Loaded strands are drawn straight and steady, only real loops stay curved.
- **Catches and releases from the video**. For 5A, [`refine`](skills/yoyo-analysis/references/LINE_EVIDENCE.md#修正搭脱和手指) moves pickups and releases to the frame where the picture shows them, and can find which finger really holds the string. [`choose`](skills/yoyo-analysis/references/LINE_EVIDENCE.md#修正搭脱和手指) then compares several solved versions frame by frame and keeps the one the picture supports best.
- **Standard finish for 5A**. [`finish`](skills/yoyo-analysis/references/LINE_EVIDENCE.md#标准收尾) runs tracing, corrections and comparison in one go and keeps the best supported version. It then applies three rules of real string: the yo-yo and the counterweight go where the string pulls them, so a route that explains both their motion and the picture clearly better replaces the old one, string that reaches a hand in two places goes round the hand, in front or behind, and string hangs loose only where the picture shows a loop or nothing pulls. It lists the moments worth checking by eye. The analysis skill runs it for every 5A clip.
- **3D replay from a single camera**: reconstructs the skeleton, hands, yo-yos, string routes, axle contacts and trajectories, then plays them as an interactive 3D scene.
- **Practice tools**: free rotation and zoom, preset views, mirror mode for opposite-handed practice, step breakdown, step looping, 0.25×–2× speed and frame stepping.
- **Original video comparison**: the source video overlay stays frame-synchronized with the 3D replay.
- **1A–5A**: dual-string 2A and 3A with wrist wraps and finger returns, 4A off-string, 5A counterweight, body wraps and axle calibration.
- **Agent workflow**: hand the bundled CLI and Skill to a local Agent; it observes, calibrates, validates and publishes the final replay to the workbench.
- **Runs locally**. The Windows x64 installer bundles the model, runtime, player and CLI. Your videos and replays stay on your computer.

## Getting started

Download the Windows x64 installer from [GitHub Releases](https://github.com/glenncain/YoYo_CopyCat/releases/latest), install it in a writable folder and launch YoYo CopyCat. While running, it downloads new versions in the background and installs them the next time you open it; replays, workspace and settings are kept. This is a fork of [EvannZhongg/YoYo_CopyCat](https://github.com/EvannZhongg/YoYo_CopyCat). It runs the local service in the system tray and opens the workbench in your browser. Data lives in `data/`, the Agent workspace defaults to `workspace/` and local state is in `.yoyo/` inside the install folder; choose a folder only you can access.

The first launch loads five editable real replays and shows the Agent guide. Copy the prompt to your local Agent to check the version and models, configure the workspace and install the [yoyo-analysis](skills/yoyo-analysis/SKILL.md) Skill. The interface defaults to Chinese; switch languages with ZH / EN in the top-right and reopen the guide any time from "Guide". Check for updates from the tray menu or the download icon in the top-right.

## Local development

Source development works on Windows, macOS and Linux. Prepare Node.js 22.12+, npm and uv. The first setup creates a Python 3.12 virtual environment and installs the dependencies; the player pages are built with Vite.

```text
node yoyo.mjs setup
node yoyo.mjs build
node yoyo.mjs models --check
node yoyo.mjs test
node yoyo.mjs start
```

Use `node yoyo.mjs test --durations` to see slow test groups. Adjust parallelism with `--jobs`, the per-group time limit with `--timeout` (seconds), or select Python files with `-p`.

Video inference and packaging need the RTMW WholeBody 133 (256×192) ONNX model matching [models/manifest.json](models/manifest.json); weights are not committed to Git. Download the OpenMMLab ONNX SDK archive and save it as `models/rtmw.zip`:

```text
curl -L -o models/rtmw.zip https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip
```

Alternatively download the extracted `end2end.onnx` from the [Hugging Face mirror](https://huggingface.co/CristianLazoQuispe/wholebodypose-weights/resolve/main/rtmpose/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.onnx) and save it as `models/end2end.onnx`. `node yoyo.mjs models --check` extracts `rtmw.zip` and verifies the SHA-256.

`node yoyo.mjs start` rebuilds missing or outdated pages and supports `--no-browser` and `--port`. See [Development and packaging](docs/development.md) for the project structure, solver internals, packaging and updates.

For a 360° preview or a spherical MP4 export from a replay JSON, see the [source development commands](docs/development.md#全景预览与视频导出).

## Using the workbench

1. Click "Upload video" and choose a division. The video is analyzed in its decoded orientation. Limits: 120 seconds and 256 MB. A fixed front-facing camera with both hands, yo-yos and strings in frame works best. Optionally enter the total string length in meters, including the part wound on the axle; for 2A and 3A the right and left strings can be set separately. See [Rope length and straight strands](docs/rope-reconstruction.md) for the length modes.
2. Click steps to jump, or loop the current step. Space plays or pauses, the arrow keys step frame by frame, drag to rotate and scroll to zoom. Turn on "Video" to compare hand positions and string routes with the source video. Click "Correct" to drag the yo-yo, counterweight or string to the right place on the video, step to other frames, and save the result as a new revision. For automatically analyzed 5A replays, mark only the yo-yo and counterweight; saving tracks the whole video again, and more marked frames give better results. Corrections do not change depth.
3. Click "Mirror" to flip the 3D model, yo-yos, strings, counterweight and trails left to right. Contact labels follow the model; step text, the source video and exported data keep their original orientation. Opening another replay resets mirror mode.
4. Open "My tricks" to filter by division and switch replays. Click outside the dialog to close it. Use the pencil to rename a trick, Enter to save and Esc to cancel. Export the current trick as JSON, or import Agent JSON as a new revision from "Upload video". Uploaded videos and replays are stored in `data/`.
5. Deleting asks you to confirm the name and cannot be undone. Local video copies and previews are cleared only when the last reference is removed. Deleting the current replay opens the next available record. The five seeded replays can also be renamed or deleted and are not restored automatically.

Turn off "Body" in "Display" to look at the hands, yo-yos and strings alone.

In 2A and 3A replays, the orange string runs from the right middle finger R10 to the blue yo-yo Y0, and the teal string from the left middle finger L10 to the purple yo-yo Y1. The pairing stays the same when hands cross, a string mounts the other yo-yo's axle or mirror mode is on. The top-left shows winding state and reconstructed string length per string color; 4A shows mounted or off-string by axle contact.

Replays now use `yoyo/4`. Each finger visit records a radial `layer`. Two strands can sit side by side or stack at one point, one string diameter apart. The player numbers layers from 1, starting at the finger. Earlier replay files must be regenerated. See [finger contact](docs/finger-contact.md) and the [cord factor graph](docs/development.md#绳路因子图).

All five divisions use one `yoyo-calibration/2` project. Each cord has its own timeline, evidence assignments and length budget. Shared turns and strand collisions are solved with separate length constraints for each cord. Use `yoyo-patch/2` with a zero-based `cord` for route and track edits. Replays use `yoyo/4`.

Adaptive reconstruction from a layered calibration checks how a strand approaches or leaves a finger and limits abrupt changes in unexplained length around the event. In a review report, inspect `fingerTimeline.events` for the free strand gap and length changes. A small gap alone cannot confirm which strand the finger caught.

## Analyze with an Agent

Configure the Agent from the first-run guide or "Guide" to load the [yoyo-analysis](skills/yoyo-analysis/SKILL.md) Skill. Keep intermediate results in the workspace `scratch/` or `replays/`. After validation and review, the Agent publishes the source video and final motion with `publish`; the workbench switches to the new replay when idle.

> Use $yoyo-analysis to analyze practice.mp4, 1A.

## Documentation

- [Development and packaging](docs/development.md): source setup, project structure, analysis and replay internals, packaging and updates.
- [From video evidence to verifiable motion](docs/annotation-flow.md): shared observation flow, multi-cord calibration, validation and troubleshooting.
- [Yo-yo, string and finger constraints](docs/finger-contact.md): finger surface contact, string length, direction and review checks.
- [Rope length and straight strands](docs/rope-reconstruction.md): length modes, why straight strands bend and how to diagnose them.
- [Yoyo analysis Skill](skills/yoyo-analysis/SKILL.md) and references, including the [motion protocol](skills/yoyo-analysis/references/PROTOCOL.md).
- Local API documentation: open `/docs` from the "Guide" dialog.

## License and feedback

This project is licensed under [PolyForm Noncommercial 1.0.0](LICENSE). Author: Evan Zhong. Report issues on [GitHub](https://github.com/EvannZhongg/YoYo_CopyCat), or zip the motion JSON and matching video and email them to [freakthrow@gmail.com](mailto:freakthrow@gmail.com). Check that the content is safe to share first.
