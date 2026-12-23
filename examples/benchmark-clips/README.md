# EYE2LASER Multi-Clip Benchmark Suite

The [current results](benchmark_summary.md) cover six source excerpts. The benchmark checks tracking coverage, motion and encoding. The [validation notes](../../docs/validation.md) describe the separate visual review and the limits of these measurements.

## Repeat the run

Copy [manifest.json](manifest.json) into a local work directory such as `jobs/suite/`. Download the original WebM files from the links below. Each `source_md5` records the original file's Wikimedia ETag for comparison before trimming. The runner reads the prepared MP4s and does not fetch or verify the originals.

Place the excerpts in `jobs/suite/clips/` using the filenames in the manifest. Run from the repository root.

```bash
python3 scripts/eye2laser_benchmark.py --manifest jobs/suite/manifest.json --work-dir jobs/benchmark
```

Check each clip's probe and both review sheets before [recording approval](../../references/automation.md). Keep source media and local job files outside Git.

## Benchmark Clip Inventory

The detector fractions below are historical sampling measurements from v1.0.0. See the current results for full-frame tracking coverage.

| ID | Scenario | Cast Mode | Shooter | Spec | FaceMesh `>=1` / `>=2` (Full-Range `>=3`) | Title & Creator | License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `01_red_carpet_duo` | Indoor warm red-carpet duo interview (frontal + profile) | `duo` | `left` | `1280x720`, `30000/1001 fps`, `360f` (`12.01s`), H.264/AAC | `100.0%` (`60/60`) / `21.7%` (`13/60`) | [*Carolyn Hennesy "General Hospital" interview at Red Carpet Events LA Grammy Lounge*](https://commons.wikimedia.org/wiki/File:Carolyn_Hennesy_%22General_Hospital%22_interview_at_Red_Carpet_Events_LA_Grammy_Lounge.webm) — **thembnevents** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `02_solo_monologue` | Studio solo camera monologue (dark space backdrop) | `solo` | `left` | `1280x720`, `30 fps`, `240f` (`8.00s`), H.264/AAC | `100.0%` (`40/40`) / `0.0%` (`0/40`) | [*NASA Interview Opportunity- Celebrate the James Webb Space Telescope's First Year Of Amazing Science With a New Observation Live Shots (SVS14349 - Amber Straughn new image)*](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Celebrate_the_James_Webb_Space_Telescope%E2%80%99s_First_Year_Of_Amazing_Science_With_a_New_Observation_Live_Shots_(SVS14349_-_Amber_Straughn_new_image).webm) — **NASA / GSFC SVS (Dr. Amber Straughn)** | [Public Domain (PD-USGov-NASA)](https://www.nasa.gov/nasa-brand-center/images-and-media/) |
| `03_glasses_speaker` | Stage-lit eyeglass speaker at 3/4 profile with strong backlight | `solo` | `left` | `1280x720`, `30 fps`, `240f` (`8.00s`), H.264/AAC | `75.0%` (`30/40`) / `0.0%` (`0/40`) | [*Keynote, A Conversation with Linus Torvalds (Open Source Leadership Summit 2017)*](https://commons.wikimedia.org/wiki/File:Keynote,_A_Conversation_with_Linus_Torvalds_(Efi9wa4Fwds).webm) — **The Linux Foundation** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `04_right_shooter_duo` | Outdoor daylight duo interview (right speaker wears glasses) | `duo` | `right` | `1280x720`, `30 fps`, `240f` (`8.01s`), H.264/AAC | `90.0%` (`36/40`) / `42.5%` (`17/40`) | [*Interview by Rupika Sharma with Abhinava Srivastava (Partnerships Working Group member)*](https://commons.wikimedia.org/wiki/File:Interview_by_Rupika_Sharma_with_Abhinava_Srivastava_(Partnerships_Working_Group_member).webm) — **Rupika Sharma** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `05_multicut_interview` | Multi-angle interview with hard scene cut (`t=4.0s`) + poster-face edge case | `solo` | `auto` | `1280x720`, `30 fps`, `241f` (`8.04s`), H.264/AAC | `100.0%` (`41/41`) / `48.8%` (`20/41`) | [*Interview- Chloe Grace Moretz (Greta)*](https://commons.wikimedia.org/wiki/File:Interview-_Chloe_Grace_Moretz_(Greta).webm) — **Sidewalks Entertainment** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `06_panel_multi` | Multi-person conference panel (4 simultaneous faces incl. glasses & mask) | `multi` | `auto` | `1280x720`, `30 fps`, `240f` (`8.00s`), H.264/AAC | `87.5%` (`35/40`) / `20.0%` (`8/40`) (`fd>=3: 87.5%`) | [*Panel at WIPO: The Right to Research in International Copyright (Full length). 10 May 2022.*](https://commons.wikimedia.org/wiki/File:Panel_at_WIPO_The_Right_to_Research_in_International_Copyright_(Full_length)._10_May_2022._(1).webm) — **PIJIP / Ben Cashdan** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

## Excerpts and Modifications

All clips are normalized to `1280x720`, H.264 (`yuv420p`), and AAC stereo audio (`44.1 kHz`). For clips 02–06, use the 30 fps filter, libx264 with the fast preset and CRF 18, and AAC at 128 kbps. Set `fps=30:start_time=0` on 02 and 03 to keep the first frame. Check frame counts before running the suite.

1. **`01_red_carpet_duo`**: `00:00:20–00:00:32` (trimmed single excerpt, 360 frames).
2. **`02_solo_monologue`**: `00:00:12–00:00:20` (trimmed single excerpt, scaled/padded to 1280x720 at 30 fps).
3. **`03_glasses_speaker`**: `00:05:00–00:05:08` (trimmed single excerpt, normalized to 1280x720 at 30 fps).
4. **`04_right_shooter_duo`**: `00:02:00–00:02:08` (trimmed single excerpt, scaled/re-encoded to 1280x720 at 30 fps).
5. **`05_multicut_interview`**: Use frames from `00:03:00–00:03:04` (120 frames) and `00:04:10–00:04:14` (121 frames including the end frame). Concatenate at 30 fps for 241 frames with a cut at frame 120. Shot A deliberately includes a *Greta* movie poster face on the left behind Chloë Grace Moretz (`recommended_shooter: "auto"` to avoid firing rays from the printed poster).
6. **`06_panel_multi`**: `00:10:00–00:10:08` (trimmed single excerpt, 240 frames at 30 fps, scaled/normalized to 1280x720). Features 3–4+ simultaneous faces in the conference room (`expected_cast_mode: "multi"`, `recommended_shooter: "auto"`).

## Evaluation Artifacts

- [`benchmark_overview.jpg`](benchmark_overview.jpg) — Archived v1.0.0 overview across all 6 benchmark clips (subject to upstream [CC BY 3.0](../../LICENSES/CC-BY-3.0-ATTRIBUTION.txt), [CC BY 4.0](../../LICENSES/CC-BY-4.0-ATTRIBUTION.txt), and [PD-USGov-NASA](../../LICENSES/PD-USGov-NASA-NOTICE.txt) terms).
- [`benchmark_summary.json`](benchmark_summary.json) & [`benchmark_summary.md`](benchmark_summary.md) — Current technical results with workspace-relative paths (original EYE2LASER outputs, [MIT](../../LICENSE)).

## Attribution & License Files

- [`../../LICENSES/CC-BY-3.0-ATTRIBUTION.txt`](../../LICENSES/CC-BY-3.0-ATTRIBUTION.txt) — `01_red_carpet_duo`, `04_right_shooter_duo`, `05_multicut_interview`, and `examples/interview-demo/`
- [`../../LICENSES/CC-BY-4.0-ATTRIBUTION.txt`](../../LICENSES/CC-BY-4.0-ATTRIBUTION.txt) — `03_glasses_speaker` and `06_panel_multi`
- [`../../LICENSES/PD-USGov-NASA-NOTICE.txt`](../../LICENSES/PD-USGov-NASA-NOTICE.txt) — `02_solo_monologue`
- [`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) — Full inventory of media, models, algorithms, and runtime libraries
- [`../../docs/licensing.md`](../../docs/licensing.md) — Redistribution & commercial-use guide
