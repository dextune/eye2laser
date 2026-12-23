# Third-party components and notices

This is the dependency, model, reference, and media inventory for the EYE2LASER workflow. Exact binaries, transitive wheel libraries, and runtime-downloaded model weights vary by installation. Prepare the full license texts and notices for your actual build before redistributing binaries or media. The [project licensing guide](docs/licensing.md) covers EYE2LASER's own files.

## Architectural reference and lineage

- **[MOV2RIG](https://github.com/dextune/mov2rig)** (`Copyright (c) 2026 DEXTUNE`, [MIT License](LICENSE)). EYE2LASER adopts MOV2RIG's agent-first repository architecture, explicit visual review and delivery approval gating (`eye2laser_delivery.py --require-approved`), example-pack organization, and third-party licensing separation.

## Content included in exports and example pack (`examples/interview-demo/`)

| Path(s) | Origin / terms | Distribution & output notes |
| --- | --- | --- |
| `01_videos/eye2laser_interview_demo.mp4`, `01_videos/eye2laser_preview.gif`, `01_videos/preview.jpg`, `02_agent_probe_and_calibration/probe_sheet.jpg`, `03_telemetry_and_qa/qa_12frames.jpg`, `03_telemetry_and_qa/qa_focus_strip.jpg` | Derived from a 12.01-second excerpt (`00:00:20–00:00:32`) of [*Carolyn Hennesy "General Hospital" interview at Red Carpet Events LA Grammy Lounge*](https://commons.wikimedia.org/wiki/File:Carolyn_Hennesy_%22General_Hospital%22_interview_at_Red_Carpet_Events_LA_Grammy_Lounge.webm) by **thembnevents**, licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). | Not covered by EYE2LASER's MIT code license. Retain [attribution, license link, and modification notice](LICENSES/CC-BY-3.0-ATTRIBUTION.txt) when redistributing the demo MP4, animated GIF preview, or derived stills. No model releases or endorsement rights are included. |
| `02_agent_probe_and_calibration/*.json`, `03_telemetry_and_qa/*.json`, `04_render_code/eye2laser_standalone.py` | Original EYE2LASER probe, calibration, telemetry, and standalone code outputs. | Original code and structured JSON schemas are [MIT](LICENSE). |

## Multi-clip benchmark dataset (`examples/benchmark-clips/` & external `raw_clips/`)

Raw `.mp4` files are kept out of Git history and referenced via `manifest.json` during validation. Each clip and any derived render or contact sheet remains under its upstream license. The composite overview sheet `examples/benchmark-clips/benchmark_overview.jpg` combines rendered frames from all 6 benchmark clips below and therefore carries the combined attribution obligations of [CC BY 3.0](LICENSES/CC-BY-3.0-ATTRIBUTION.txt), [CC BY 4.0](LICENSES/CC-BY-4.0-ATTRIBUTION.txt), and [PD-USGov-NASA](LICENSES/PD-USGov-NASA-NOTICE.txt). Structured metric outputs (`benchmark_summary.json`, `benchmark_summary.md`) are original EYE2LASER outputs under [MIT](LICENSE).

| Clip ID | Title & creator | Source URL & excerpt | License & notice file | Modifications |
| --- | --- | --- | --- | --- |
| `01_red_carpet_duo` | *Carolyn Hennesy "General Hospital" interview at Red Carpet Events LA Grammy Lounge* — **thembnevents** | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Carolyn_Hennesy_%22General_Hospital%22_interview_at_Red_Carpet_Events_LA_Grammy_Lounge.webm) (`00:00:20–00:00:32`) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) ([notice](LICENSES/CC-BY-3.0-ATTRIBUTION.txt)) | Trimmed 12.01s excerpt (`360f`, `29.97 fps`), `1280x720` H.264/AAC. |
| `02_solo_monologue` | *NASA Interview Opportunity- Celebrate the James Webb Space Telescope's First Year Of Amazing Science With a New Observation Live Shots (SVS14349 - Amber Straughn new image)* — **NASA / GSFC SVS (Dr. Amber Straughn)** | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Celebrate_the_James_Webb_Space_Telescope%E2%80%99s_First_Year_Of_Amazing_Science_With_a_New_Observation_Live_Shots_(SVS14349_-_Amber_Straughn_new_image).webm) (`00:00:12–00:00:20`) | [Public Domain (PD-USGov-NASA)](https://www.nasa.gov/nasa-brand-center/images-and-media/) ([notice](LICENSES/PD-USGov-NASA-NOTICE.txt)) | Trimmed 8.00s excerpt (`240f`, `30 fps`), scaled/padded to `1280x720` H.264/AAC. No NASA endorsement implied. |
| `03_glasses_speaker` | *Keynote, A Conversation with Linus Torvalds (Open Source Leadership Summit 2017)* — **The Linux Foundation** | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Keynote,_A_Conversation_with_Linus_Torvalds_(Efi9wa4Fwds).webm) (`00:05:00–00:05:08`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([notice](LICENSES/CC-BY-4.0-ATTRIBUTION.txt)) | Trimmed 8.00s excerpt (`240f`, `30 fps`), normalized to `1280x720` H.264/AAC. |
| `04_right_shooter_duo` | *Interview by Rupika Sharma with Abhinava Srivastava (Partnerships Working Group member)* — **Rupika Sharma** | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Interview_by_Rupika_Sharma_with_Abhinava_Srivastava_(Partnerships_Working_Group_member).webm) (`00:02:00–00:02:08`) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) ([notice](LICENSES/CC-BY-3.0-ATTRIBUTION.txt)) | Trimmed 8.01s excerpt (`240f`, `30 fps`), scaled/re-encoded to `1280x720` H.264/AAC. |
| `05_multicut_interview` | *Interview- Chloe Grace Moretz (Greta)* — **Sidewalks Entertainment** | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Interview-_Chloe_Grace_Moretz_(Greta).webm) (`00:03:00–00:03:04` + `00:04:10–00:04:14`) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) ([notice](LICENSES/CC-BY-3.0-ATTRIBUTION.txt)) | Concatenated two 4.00s camera angles (hard cut at `t=4.0s`; `241f`, `30 fps`), `1280x720` H.264/AAC. |
| `06_panel_multi` | *Panel at WIPO: The Right to Research in International Copyright (Full length). 10 May 2022.* — **PIJIP (American University Washington College of Law) / Ben Cashdan** | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Panel_at_WIPO_The_Right_to_Research_in_International_Copyright_(Full_length)._10_May_2022._(1).webm) (`00:10:00–00:10:08`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([notice](LICENSES/CC-BY-4.0-ATTRIBUTION.txt)) | Trimmed 8.00s excerpt (`240f`, `30 fps`), scaled/normalized to `1280x720` H.264/AAC. |

## Model files and research references

EYE2LASER does **not** commit binary `.onnx` or `.tflite` weights to Git. Weights are resolved from installed wheels or downloaded on first run into the ignored `models/` directory (or `EYE2LASER_MODEL_DIR`).

| Model artifact | Source & code license | Dataset / weight terms to check before redistribution |
| --- | --- | --- |
| `mobileone_s0_gaze.onnx` | [`yakhyo/gaze-estimation`](https://github.com/yakhyo/gaze-estimation) (`Copyright (c) 2024 Yakhyokhuja Valikhujaev`, **MIT License** for repository source code; MobileOne backbone concept from Apple's [`ml-mobileone`](https://github.com/apple/ml-mobileone)). | Trained on **[Gaze360](http://gaze360.csail.mit.edu/)** (*Kellnhofer et al., "Gaze360: Physically Unconstrained Gaze Estimation in the Wild", ICCV 2019*). Gaze360 dataset terms restrict dataset redistribution and may impose non-commercial conditions depending on agreement; verify weight licensing independently before bundling `mobileone_s0_gaze.onnx` inside a commercial product. |
| `face_detection_short_range.tflite` & `face_landmark_with_attention.tflite` | Bundled inside the [`mediapipe==0.10.21` wheel](https://pypi.org/project/mediapipe/0.10.21/) ([Google AI Edge MediaPipe](https://github.com/google-ai-edge/mediapipe), **Apache-2.0**). | Follow [Apache-2.0 Section 4](https://www.apache.org/licenses/LICENSE-2.0) and verify the MediaPipe Face Mesh / Iris model cards when redistributing wheel artifacts. |

## Algorithms and academic papers referenced

Original clean-room Python implementations in `scripts/` reference the mathematical formulations from:

- **One-Euro Filter**: Géry Casiez, Nicolas Roussel, Daniel Vogel, *"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"*, CHI 2012 (clean-room implementation in `scripts/eye2laser_common.py`, MIT).
- **Eye Aspect Ratio (EAR)**: Tereza Soukupová and Jan Čech, *"Real-Time Eye Blink Detection using Facial Landmarks"*, CVWW 2016 (6-point vertical eyelid ratio implemented in `scripts/eye2laser_gaze.py`, MIT).
- **Kåsa Algebraic Circle Fit**: István Kåsa, *"A circle fitting procedure and its error analysis"*, IEEE Transactions on Instrumentation and Measurement, 1976 (5-landmark iris circle solver in `scripts/eye2laser_gaze.py`, MIT).
- **Gaze-LLE & Depth Anything V2** (architectural background references): Fiona Ryan et al., *"Gaze-LLE: Gaze Target Estimation via Large-Scale Learned Encoders"*, CVPR 2025; Lihe Yang et al., *"Depth Anything V2"*, NeurIPS 2024 (neither codebase nor weights are bundled).

## Installed tools, libraries, and fonts

| Stage | Components | License & verification notes |
| --- | --- | --- |
| Core runtime & numerical | [Python](https://docs.python.org/3/license.html) (PSF-2.0), [NumPy](https://numpy.org/doc/stable/license.html) (BSD-3-Clause) | Retain wheel notices when shipping frozen binaries. |
| Neural inference | [ONNX Runtime](https://github.com/microsoft/onnxruntime) (`onnxruntime`, MIT) | Check execution-provider shared libraries if bundling native binaries. |
| Vision & optical flow | [OpenCV](https://github.com/opencv/opencv) (`opencv-python-headless`, Apache-2.0) | Inspect wheel contents for transitive codec/image libraries. |
| HUD typography | [Pillow](https://python-pillow.org/) (HPND / MIT-CMU); system TrueType fonts (`Noto Sans` / `Noto Sans Mono` under **SIL Open Font License 1.1**, or `DejaVu Sans` under **Bitstream Vera / Arev** license) | Fonts are read from the host OS (`/usr/share/fonts/`) at runtime and are never copied into the repository. |
| Video & audio muxing | [FFmpeg and ffprobe](https://ffmpeg.org/legal.html) (`libx264`, `aac`) | Invoked as a separate system process via stdin pipe. Builds enabling `libx264` (`--enable-gpl`) are governed by **GPL-2.0-or-later**; verify GPL obligations if you distribute an FFmpeg binary alongside your app. |

## Update this inventory

For every added dependency, pretrained weight, font, or media clip, record the version, upstream URL, license, integration boundary, and separate decisions for commercial use and redistribution. Follow the checklist in [AGENTS.md](AGENTS.md) and [docs/licensing.md](docs/licensing.md).
