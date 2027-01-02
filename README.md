<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
    <img alt="shoebox: local batch photo-archive restorer" src=".github/assets/banner-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" /><img alt="Quick Start" src=".github/assets/btn-1-light.svg" height="34" /></picture></a>&nbsp;
  <a href="https://github.com/Booyaka101/shoebox/releases/tag/v1.3.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" /><img alt="Release v1.3.0" src=".github/assets/btn-2-light.svg" height="34" /></picture></a>&nbsp;
  <a href="#pipeline-and-qa"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" /><img alt="Pipeline and QA" src=".github/assets/btn-3-light.svg" height="34" /></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/shoebox/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/shoebox/ci.yml?branch=master&style=flat-square&label=CI&labelColor=181816&color=1f6f4a" /></a>
  <a href="https://github.com/Booyaka101/shoebox/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/Booyaka101/shoebox?style=flat-square&label=release&labelColor=181816&color=c24d2c" /></a>
  <img alt="Python 3.10 and 3.11" src="https://img.shields.io/badge/python-3.10%20%7C%203.11-5c5a54?style=flat-square&labelColor=181816" />
  <img alt="Windows with NVIDIA CUDA" src="https://img.shields.io/badge/platform-Windows%20%7C%20CUDA-5c5a54?style=flat-square&labelColor=181816" />
  <a href="LICENSE"><img alt="License: MIT plus third-party notices" src="https://img.shields.io/badge/license-MIT%20%2B%203P-5c5a54?style=flat-square&labelColor=181816" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline-and-qa">Pipeline &amp; QA</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>&nbsp;&middot;&nbsp;<a href="CHANGELOG.md">Changelog</a>
</p>

Free, local, batch photo-archive restorer for Windows PCs with an NVIDIA GPU. Point it at a folder of scanned family photos; it writes a restored copy of each (your originals are never modified), opens a before/after review gallery in your browser, queues the photos it is unsure about, exports a clean archival set with sidecar metadata and a contact-sheet PDF, and can push the results to your own Immich server. No account, no upload, no limits.

<p align="center">
  <img src="docs/before-after.jpg" alt="Before and after restoration of Russell Lee, San Antonio 1939" width="100%" /><br />
  <sub>Russell Lee, San Antonio 1939. Colorized with DeOldify, faces restored with CodeFormer.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshot-ui.png" alt="shoebox web UI showing presets and review gallery" width="100%" /><br />
      <sub>Batch launcher, presets, live review gallery, and QA flags</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshot-lightbox.png" alt="shoebox full-size lightbox comparison viewer" width="100%" /><br />
      <sub>Full-size lightbox viewer with split slider and A|B toggle</sub>
    </td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
    <img alt="shoebox sample run output" src=".github/assets/demo-light.svg" width="100%" />
  </picture>
</p>

<details>
<summary><strong>Animated UI walkthrough (GIF)</strong></summary>

<p align="center">
  <img src="docs/demo.gif" alt="shoebox animated demo walkthrough" width="100%" />
</p>

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Quick Start

Photo-restoration apps either run in the cloud (upload your family photos, hit a per-day limit, pay a subscription) or ship as research code that expects a Python environment and command line. shoebox is a desktop batch tool: one click to start, an overnight run over hundreds of scans, and a review gallery waiting in the morning.

### Requirements

- Windows 10/11 with an NVIDIA GPU (4 GB+ VRAM; anything from the last decade works)
- Python 3.10 or 3.11 on PATH (python.org installer, tick "Add python.exe to PATH")
- Internet for the first run: ~900 MB of model weights are downloaded once
- Without a GPU it falls back to CPU with a warning; expect minutes per photo instead of seconds

### Install and launch

Double-click `run.bat`. It creates `.venv`, installs PyTorch with CUDA 12.6 (or CPU PyTorch if no NVIDIA GPU is detected) plus the dependencies in `requirements.txt`, starts the app, and opens `http://127.0.0.1:8545` in your browser.

1. Pick or paste the folder of scans (`jpg`, `jpeg`, `png`, `tif`, `tiff`, `bmp`, `webp`).
2. Choose a preset (`low`, `balanced`, or `max`), whether to colorize black-and-white photos, and whether to upscale the background 2x. Expand **Archival & Identity QA** to pick an output format (`auto`, `jpeg`, `png`, `tiff`, `avif`, `jxl`), 8-bit or 16-bit depth (PNG/TIFF), XMP preservation, codec fallback, or ArcFace fidelity auto-tuning.
3. Click **Start**. Progress tracks the current stage and photo while completed images stream into the gallery.
4. Review the gallery: drag left/right on any photo to compare, click **View large** (or double-click) for the full-size lightbox, and filter with **All / Clean / Flagged**.
5. Flagged photos are queued for attention; re-run them at higher fidelity if desired, or leave them as is.
6. Click **Export** to copy the restored set, sidecar JSONs, and `contact-sheet.pdf` to the job's export folder, or **Push to Immich** to upload to your own Immich server.

Not sure where to start? **Use 5 sample photos** fills the form with the bundled public-domain Library of Congress scans in `examples/loc-families/` so you can watch a full run in about a minute.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Pipeline and QA

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
    <img alt="shoebox five-stage restoration pipeline" src=".github/assets/pipeline-light.svg" width="100%" />
  </picture>
</p>

Heavy models load per stage and unload between stages to stay inside modest VRAM. Stage 0 drops decoded images after measuring them and buffers colorized intermediates to a temp directory, keeping memory flat regardless of folder size.

### Presets

The preset sets CodeFormer's fidelity dial (`w`). Lower `w` lets the model invent more detail (better for heavy damage, riskier for likeness); higher `w` stays closer to the original face.

| Preset | `w` | Colorization render size | Use for |
| --- | --- | --- | --- |
| low fidelity | `0.2` | 336 px | Heavy damage; the model takes over |
| balanced | `0.5` | 512 px | Default; CodeFormer's own trade-off |
| max fidelity | `0.9` | 720 px | Stay closest to the real person |

**Re-run at higher fidelity** moves a single photo one step up this ladder.

### QA flags

Flags are advisory so you can review and decide in the gallery:

- Face restoration failed for any face (CodeFormer normally pastes the original back silently; shoebox flags it)
- Fewer faces are detected in the restored photo than in the original
- Sharpness (Laplacian variance) dropped more than 15% (can fire when RealESRGAN smoothing outpaces 2x detail gain)
- A black-and-white photo went through colorization but stayed grayscale
- Face identity similarity dropped below threshold during ArcFace fidelity checking (`face identity similarity below threshold - review`)

### Lightbox shortcuts

| Key | Action |
| --- | --- |
| <kbd>Space</kbd> | Toggle split between original and restored (A\|B) |
| <kbd>&larr;</kbd> | Previous photo in the active filter |
| <kbd>&rarr;</kbd> | Next photo in the active filter |
| <kbd>Esc</kbd> | Close the lightbox viewer |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Telemetry

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
    <img alt="shoebox measured telemetry" src=".github/assets/metrics-light.svg" width="100%" />
  </picture>
</p>

On an RTX 4090 with the `balanced` preset, colorization, and 2x upscaling enabled, outputs double in size (`724x1024` to `1448x2048`). Across the five LOC sample scans plus one corrupt file (`job 20261003-124214-89d303`), shoebox restored 5 photos, flagged 3 for advisory review (`faces` and/or `sharpness`), and skipped the corrupt file cleanly.

New in **v1.2.0** (`71/71` CPU CI tests passing):

- **Web UI parity for archival and ArcFace options**: `GET /status` reports installed codec availability (`jpeg`, `png`, `tiff`, `avif`, `jxl`) and local ArcFace ONNX cache status. Step 1 exposes all nine archival and auto-tuning fields in a collapsible **Archival & Identity QA** panel, and gallery cards plus the lightbox show format/bit-depth, tuned `w_final`, identity drift chips, and minimum cosine similarity.
- **Landmark alignment, 16-bit TIFF SubIFDs, sheet codecs, and `/resume` safety**: ArcFace auto-tuning receives projected RetinaFace 5-point landmarks (with `FFHQ_TEMPLATE_512` fallback), 16-bit TIFF exports preserve EXIF SubIFD (`34665`) and GPS IFD (`34853`) with `II`/`MM` endianness handling and Orientation stripped, `sheet.build()` registers optional AVIF/JXL Pillow plugins before opening images, `/resume` enforces `JOBS_LOCK` and the 8-job cap while updating `_active_job_id`, and `POST /jobs` rejects effective `w_min > w_max` with HTTP 400.

Previously in **v1.1.0** (`69/69` tests passing):

- **5-point ArcFace fidelity auto-tuning**: Umeyama 5-point similarity alignment (`ARCFACE_TEMPLATE_112`, `FFHQ_TEMPLATE_512`), local-cache-only `w600k_r50.onnx` CPU embedder (`onnxruntime` / OpenCV DNN fallback), and bounded search over CodeFormer fidelity `w` per face with safe fallback and identity-drift flagging.
- **Lossless XMP metadata and 16-bit archival output**: `app/archival.py` preserves Orientation-stripped EXIF, verbatim XMP XML plus `shoebox:` / `xmpMM:History` restoration provenance (with `.xmp` sidecar fallback), IPTC, and ICC profiles across 8/16-bit PNG, 8/16-bit TIFF, AVIF, and JXL, while keeping default 8-bit JPEG output backwards compatible.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Reference

<details>
<summary><strong>Batch workflow, recovery, outputs, and Immich push</strong></summary>

- **Pause, resume, and multi-folder queue**: Pause stops after the current photo; Resume finishes the remaining photos into the same job. Up to 8 folders can be queued at once and run in submission order. Old jobs can be deleted from the history dropdown (blocked while queued or running).
- **Crash recovery**: Each photo is written to disk as soon as it finishes. Closing the app mid-run marks the job *interrupted* on next launch with a **Resume** button that processes only the unfinished photos. Every job in **Previous jobs** stays openable (gallery, export, contact sheet, Immich push) across restarts.
- **Job layout**: Results land in `results/<job id>/`: `restored/` (images + sidecar `.json` records containing source hash, models, preset, face counts in/out, sharpness in/out, errors, and flags), `export/` (copied restored set + sidecars + `contact-sheet.pdf`), and `job.json`.
- **Metadata**: Default 8-bit JPEG outputs keep source EXIF (dates, camera, GPS for Immich timelines) with Orientation stripped after baking into pixels. In v1.1.0, `app/archival.py` supports lossless XMP XML (plus `shoebox:` / `xmpMM:History` provenance and `.xmp` sidecars), IPTC, and ICC preservation across 8/16-bit PNG, TIFF, AVIF, and JXL. Note that PNG, TIFF, BMP, and WebP inputs default to PNG for browser viewing when `output_format` is `auto`.
- **Immich push**: Enter your server URL and API key (Immich web UI -> Account settings -> API keys). shoebox creates an album named `Restored <folder name>` if needed, uploads each restored photo (including `.xmp` `sidecarData` and archival MIME types `image/avif`, `image/jxl`, `image/tiff`), and adds it to the album. Failed uploads remain in a retry queue in the job folder and drain first on the next push; photos already in the album are not uploaded twice.
- **Privacy**: Your photos never leave your machine. The app binds to `127.0.0.1`, has no accounts and no telemetry, and only makes network calls for first-run model weight downloads and Immich pushes you trigger yourself.

</details>

<details>
<summary><strong>API request options and environment variables</strong></summary>

`POST /jobs` accepts the following validated fields (`app/main.py`):

| Field | Default | Values / range | Notes |
| --- | --- | --- | --- |
| `folder` | required | path | Source directory of scans |
| `preset` | `"balanced"` | `low`, `balanced`, `max` | CodeFormer fidelity ladder |
| `colorize` | `true` | bool | Run DeOldify on low-saturation scans |
| `upscale_bg` | `false` | bool | Optional RealESRGAN 2x background upscale |
| `output_format` | `"auto"` | `auto`, `jpeg`, `jpg`, `png`, `tiff`, `tif`, `avif`, `jxl` | Archival output codec |
| `bit_depth` | `8` | `8`, `16` | 16-bit supported on archival PNG/TIFF |
| `auto_tune_w` | `false` | bool | Closed-loop ArcFace fidelity auto-tuning |
| `identity_threshold` | `0.65` | `0.0..1.0` | Minimum cosine similarity before flagging |
| `w_min` | `null` | `0.0..1.0` | Lower bound for `w` tuning (`null` uses active preset `w`; must be `<= w_max`) |
| `w_max` | `0.95` | `0.0..1.0` | Upper bound for `w` tuning |
| `tune_max_steps` | `5` | `1..20` | Max bounded steps per face |
| `preserve_xmp` | `true` | bool | Preserve XMP XML and write `.xmp` sidecar fallback |
| `fallback_on_missing_codec` | `false` | bool | Fall back to lossless PNG if AVIF/JXL plugin is missing |

Environment variables read by the app:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SHOEBOX_PORT` | `8545` | Local HTTP port for the web UI and API |
| `SHOEBOX_DEVICE` | auto | Force device (e.g. `cpu`) |
| `SHOEBOX_WEIGHTS` | `weights/` | Custom model weights directory |
| `SHOEBOX_ARCFACE_MODEL` | weights cache | Optional path to local `w600k_r50.onnx` |

</details>

<details>
<summary><strong>How it works, model weights, and licensing</strong></summary>

Per photo: saturation heuristic (already-color photos skip colorization) -> DeOldify artistic colorization -> CodeFormer face restoration (RetinaFace detection, face parsing for blending, optional ArcFace fidelity auto-tuning) -> optional RealESRGAN x2 background upscale -> quality metrics, flags, and metadata preservation.

Weights downloaded on first use:

- CodeFormer: `codeformer.pth`, `detection_Resnet50_Final.pth`, `parsing_parsenet.pth`, and `RealESRGAN_x2plus.pth` from pinned v0.1.0 release URLs in [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer)
- DeOldify: `ColorizeArtistic_gen.pth` from `data.deepai.org` (MIT-licensed per the [DeOldify README](https://github.com/jantic/DeOldify))

CodeFormer's library is vendored under `app/vendor/` with a small `basicsr` shim because the published `basicsr` package does not import on `torchvision >= 0.17`; `app/vendor/PROVENANCE.md` lists every file and edit.

Licensing summary (see [LICENSE](LICENSE)):

- shoebox itself is MIT-licensed (`Copyright (c) 2026 shoebox contributors`).
- CodeFormer's facelib and architecture (`app/vendor/facelib`, `app/vendor/codeformer_arch.py`, `app/vendor/basicsr/archs/vqgan_arch.py`) are under **S-Lab License 1.0** (non-commercial research use); read it before selling anything built on it.
- DeOldify-derived code (`app/vendor/deoldify/`) is MIT-licensed; the fastai layer subset is Apache-2.0.
- Pretrained weights are downloaded on first run and are not distributed with this repository.

</details>

<details>
<summary><strong>Limitations and troubleshooting</strong></summary>

**Limitations**

- No scratch/dust removal or inpainting (v2 idea), no film-negative inversion, no video
- Face restoration is tuned for old scans of people; landscapes only get colorization and (optionally) 2x upscaling
- Very large TIFFs decode to 8-bit by default; photos above 24 megapixels trigger a slow-run warning, and RealESRGAN's tiled pass takes extra time
- On GPU-less machines everything works, just slowly
- The QA face-count check is a heuristic: profile faces lost in restoration can be flagged even when the result looks fine
- Optional AVIF/JXL encoding requires the matching Pillow codec plugin (or `fallback_on_missing_codec: true`)

**Troubleshooting**

- **"Python 3.11 is required"**: Install from python.org, tick "Add python.exe to PATH", then run `run.bat` again.
- **Windows protected your PC**: `run.bat` is a plain script; click *More info* -> *Run anyway*.
- **"No NVIDIA GPU detected"**: `run.bat` installs the CPU PyTorch build; expect minutes per photo instead of seconds.
- **CUDA errors / CPU banner in the UI**: Usually a driver too old for the CUDA 12.6 wheels; update the NVIDIA driver, or force CPU with `set SHOEBOX_DEVICE=cpu` before starting.
- **Port already in use**: shoebox is already running; open `http://127.0.0.1:8545`, or set `SHOEBOX_PORT=8546` first.
- **Model download stopped halfway**: Delete the matching `.part` file in `weights\` (or re-run; partial files are cleaned automatically) and start the job again.

</details>

<details>
<summary><strong>Tests and distribution</strong></summary>

Run the full test suite:

```powershell
.venv\Scripts\python.exe -m pytest tests\ -v
```

The suite restores the five public-domain LOC sample photos end to end with the real models (`examples/loc-families/`), checks that originals stay byte-identical, exercises the Immich client against a mock server, and covers the ArcFace fidelity auto-tuning and archival XMP modules.

**CI** (`.github/workflows/ci.yml`) runs unit, API, ArcFace tuning, and archival XMP tests on CPU PyTorch across Python 3.11.

**Distribution**: Clone or download a release zip containing `run.bat`; users unzip and double-click `run.bat`.

</details>
