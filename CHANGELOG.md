# Changelog

## 1.3.0 - 2027-01-02

Booyaka v3 design system refresh for the local web UI, plus gallery search, theme persistence, metric ledger, and keyboard shortcuts.

- **Pure Paper / Crisp Obsidian theme**: Replaced the legacy dark gold stylesheet in `web/index.html` with Booyaka v3 CSS tokens and Signal Terracotta accents, zero external CDN dependencies, `prefers-color-scheme` detection, `localStorage["booyaka:theme"]` persistence, `?embed=1` mode, and same-origin `postMessage` theme sync. Kept the lightbox always-dark in Crisp Obsidian for accurate color evaluation.
- **Top Instrument Bar and Metric Ledger**: Added the sticky 46px topbar with the Booyaka101 emblem, section jump tabs (Setup / Review / Export), device telemetry pill, shortcuts popover button, and theme toggle, plus an inline hairline metric ledger tracking job status, restored/flagged/skipped counts, and active job id.
- **Gallery search and keyboard shortcuts**: Added live filename/flag search in the Review Gallery (`/`), a keyboard shortcuts popover (`?`), `Ctrl+Enter`/`Cmd+Enter` to start jobs, `Escape` dismissal, and lightbox arrow/`Space` handling, along with `aria-selected` filter tabs.
- **Tactile controls and accessibility polish**: Replaced native checkboxes/select chrome with `.sw-control` switches and custom SVG-chevron selects, kept all 81 existing DOM IDs and API handlers intact, added keyboard focus outlines on `.bit-opt` and the card compare slider, prevented a 1px border shift on the bit-depth toggle, and hid the `/` search badge while focused or non-empty.
- **Tests**: 71/71 CPU CI tests passing (67 API/ArcFace/archival/Immich + 4 pipeline unit tests).

## 1.2.0 - 2027-01-01

Web UI parity for v1.1.0 archival and ArcFace controls, plus landmark, 16-bit TIFF SubIFD, contact-sheet codec, and `/resume` fixes.

- **Web UI archival and ArcFace controls**: Exposed `capabilities` (`codecs` for `jpeg`, `png`, `tiff`, `avif`, `jxl` plus `arcface_available` and `arcface_model`) on `GET /status`. Added a collapsible **Archival & Identity QA** section under Step 1 in `web/index.html` with codec/ArcFace availability badges, `output_format`, `bit_depth` (8/16-bit enabled for PNG/TIFF), `preserve_xmp`, `fallback_on_missing_codec`, `auto_tune_w`, and conditional `identity_threshold`, `w_min`, `w_max`, and `tune_max_steps` inputs wired into `POST /jobs`. Gallery cards and lightbox info now display output format/bit-depth, tuned `w_final`, identity drift chips, and minimum cosine similarity.
- **5-point landmark handoff to ArcFace auto-tuning**: Projected `helper.all_landmarks_5[idx]` through `helper.affine_matrices[idx]` into cropped face coordinates via `_project_face_landmarks_5`, and detected restored-crop landmarks via `_detect_crop_landmarks_5` when `helper.face_detector` is available. Falls back cleanly to `FFHQ_TEMPLATE_512` when landmarks or affine matrices are absent or invalid.
- **16-bit TIFF EXIF SubIFD and GPS preservation**: Removed tags `34665` and `34853` from `_TIFF_STRUCTURAL_TAGS`, parsed TIFF headers via `_parse_tiff_header`, and relocated EXIF SubIFD (`34665`, including `DateTimeOriginal`, `ExposureTime`, `FNumber`, `ISOSpeedRatings`, and nested `40965`) and GPS IFD (`34853`) as TIFF LONG (type 4, count 1) IFD0 entries with `II`/`MM` byte-order conversion and `Orientation` (`274`) stripped.
- **Contact-sheet optional codec support**: Added `archival.register_optional_codecs()` (checking both `Image.OPEN` and `Image.SAVE`) and called it at the top of `sheet.build()` so AVIF/JXL outputs render thumbnails when optional Pillow plugins are installed.
- **`/resume` concurrency and `w_min`/`w_max` validation**: Extracted `MAX_QUEUED_JOBS = 8` and `_check_queue_cap()`, guarded `/resume` state transitions, delete checks, and saves under `JOBS_LOCK`, updated `_active_job_id` on resume, and validated effective `w_min` (preset `w` when `w_min` is `null`) against `w_max` in `POST /jobs` and `pipeline.run_pipeline()` instead of silently clamping `w_max`.
- Tests: 71/71 CPU CI tests passing (67 API/ArcFace/archival/Immich + 4 pipeline unit tests; 13 new regression cases over v1.1.0).

## 1.1.0 - 2026-12-20

Closed-loop 5-point ArcFace fidelity auto-tuning and lossless XMP 16-bit archival output.

- **5-point aligned ArcFace identity QA and fidelity auto-tuning**: Added
  Umeyama 5-point similarity alignment (`ARCFACE_TEMPLATE_112`,
  `FFHQ_TEMPLATE_512`), local-cache-only `w600k_r50.onnx` CPU embedder
  (`onnxruntime` / OpenCV DNN fallback), injectable `ArcFaceIdentityEvaluator`,
  and bounded binary/grid search (`tune_face_fidelity`) over CodeFormer
  fidelity `w` per face with safe fallback and `qa.IDENTITY_DRIFT` flagging.
- **Lossless XMP metadata preservation and 16-bit archival outputs**: Added
  `app/archival.py` preserving EXIF (Orientation-stripped), verbatim XMP XML
  plus `shoebox:` / `xmpMM:History` restoration provenance (with `.xmp`
  sidecar fallback), IPTC, and ICC profiles across 8/16-bit PNG, 8/16-bit
  TIFF, AVIF, and JXL (with clear `CodecUnavailableError` or optional lossless
  PNG fallback), keeping default 8-bit JPEG output backwards compatible.
- **Immich and API integration**: Added archival MIME types (`image/avif`,
  `image/jxl`, `image/tiff`) and `.xmp` `sidecarData` upload support in
  `app/immich.py`, plus validated archival/auto-tune request options in
  `app/main.py`.
- Tests: 69/69 (45 baseline + 24 new ArcFace tuning and archival XMP tests).

## 1.0.7 - 2026-12-04

Hardening and live UI polish.

- **Missing-originals fallback**: When viewing an older job whose source
  folder was moved or unplugged, `/pairs` reports `before: null` and the
  gallery and lightbox render the full restored photo cleanly with a notice
  instead of a black broken-image split.
- **Stage 1 error isolation**: A colorization error on one photo now skips
  just that photo instead of aborting the rest of the batch.
- **Atomic job writes and locking**: `job.json` writes go through a temp file
  and `os.replace`, `create_job` guards `JOBS` under `JOBS_LOCK`, and summary
  recomputation is shared via `_recompute_summary`.
- **Live gallery and lightbox polish**: Unchanged gallery cards are no longer
  recreated during live polls, switching history away from a paused or
  interrupted job clears stale Run/Resume controls, and the lightbox supports
  dragging directly on the image stage.
- Tests: 45/45.

## 1.0.6 - 2026-12-04

Reliability, memory, and UI polish release.

- **Flat memory during batch runs**: Stage 0 now drops decoded images after
  measuring them and buffers colorized intermediates to a temp directory,
  keeping RAM flat regardless of folder size.
- **2x upscaling without faces**: Landscapes and scans with zero detected
  faces now run through RealESRGAN 2x when background upscaling is enabled.
- **Rerun fixes**: Re-running a flagged photo now updates the job summary
  counts, unloads GPU models afterward, and appends a cache-buster to gallery
  URLs so the new result appears immediately.
- **Resume and job persistence**: `job.json` no longer persists transient
  pause state, and resuming a paused or interrupted job preserves the full
  total photo count.
- **Export and reveal**: `/export` now includes `contact-sheet.pdf` when
  present. `/reveal` validates `job_id` through `_get_job`, uses
  `Path.is_relative_to`, and supports macOS/Linux file managers.
- **Immich MIME type**: Unknown file extensions keep `application/octet-stream`
  instead of an invalid `image/application/octet-stream`.
- **Web UI**: Escape filenames, flags, URLs, and metadata in gallery cards
  (XSS fix); show live counts on All / Clean / Flagged tabs; keep live gallery
  cards alphabetically sorted; sync lightbox navigation with the active filter
  and show `N / M` position; remember the Immich server URL in `localStorage`.
- **CI and metadata**: Added Python CI workflow (`.github/workflows/ci.yml`),
  fixed repository URLs in `pyproject.toml`, and cleaned up `README.md`.
- Tests: 42/42.

## 1.0.5 — 2026-10-04

UI/UX round.

- **Lightbox viewer**: click *View large* (or double-click a photo) to inspect
  at full size with the before/after split; A|B toggle, slider, ←/→ to move
  between photos, Space to flip, Esc to close.
- **Live gallery**: finished photos appear in the review grid while the job
  is still running, instead of only at the end.
- **Filter tabs** (All / Clean / Flagged) above the gallery for large batches.
- **"Use 5 sample photos"** button fills the form with the bundled
  public-domain samples for a first try.
- Immich album name field; job warnings now visible in the UI; gallery sorted
  by filename instead of completion order; hover states on buttons.
- Tests: 36/36.

## 1.0.4 — 2026-10-04

Fourth loop: history and recovery across restarts.

- Every past job now opens after closing and reopening the app — the history
  dropdown, gallery, export, contact sheet and Immich push all work from the
  job's files on disk (previously only the newest job survived a restart).
- **Resume after a crash.** An *interrupted* job (the app was closed
  mid-run) can now be resumed: shoebox works out which photos never
  finished and processes exactly those into the same job.
- `/status` accepts `?job_id=`, so the UI follows the selected job instead
  of always the newest one; the Resume button is offered for paused and
  interrupted jobs.
- Job ids are path-sanitized; contact sheets decode large JPEGs at thumbnail
  resolution (faster builds) and use a real font for captions.
- One worker thread for the life of the process instead of one per UI
  session.
- Tests: 36 (restart survival, interrupted-resume, path-safety, empty-job
  contact sheet).

## 1.0.3 — 2026-10-03

Third loop: the batch-workflow release.

- **Pause and resume.** Pause stops after the current photo and remembers
  what is left; Resume processes the remainder into the same job. Verified
  live: paused during colorization (5 remaining), resumed to done.
- **Queue multiple folders.** Submitting a job while another runs queues it
  (up to 8) instead of refusing; the worker runs them in order.
- **Delete old jobs** from the Previous-jobs dropdown (refuses while a job
  is queued/running).
- **Contact-sheet PDF** of the restored set (12 labelled thumbnails per
  page) next to the export button.
- The photo currently being processed shows in the progress bar; gallery
  metadata lines no longer render `undefined` for missing sidecars.
- Fixed a race found by the new endpoint tests: cancelling a job that the
  worker had just dequeued could be overwritten by the job's own start-up,
  so the job ran to completion. Cancelling a queued job now also raises the
  pipeline's cancel flag; the worker re-checks under the lock.
- Tests: 32 (pause/resume, queue ordering, queued-cancel race, delete,
  contact sheet).

## 1.0.2 — 2026-10-03

Second review loop: archive fidelity and launcher polish.

- Restored JPEGs and TIFFs now keep the source photo's EXIF (dates, camera,
  GPS) so Immich timelines survive the restore; the Orientation tag is
  stripped because the restore bakes the rotation into the pixels. PNG
  outputs stay EXIF-free by design.
- run.bat detects the GPU: no NVIDIA card means the CPU PyTorch build is
  installed instead of the 2.5 GB CUDA one; failed installs now explain
  themselves and pause instead of vanishing.
- "Port already in use" prints a friendly hint instead of a stack trace.
- Exports now include each photo's sidecar JSON next to the image.
- Jobs warn (in the UI) when photos above 24 megapixels will be slow.
- Tests: 26 (EXIF kept / orientation stripped / export sidecar cases).

## 1.0.1 — 2026-10-03

Review-pass fixes and enhancements.

- Photos are written to `restored/` the moment each one finishes; closing the
  app mid-job keeps everything already written, and the job shows up as
  "interrupted" on the next start (previously such a job blocked new ones
  with a "already running" error until its status file was deleted).
- Memory now stays flat per photo instead of growing with folder size —
  inputs and intermediates are released as soon as each photo is written.
- Filenames with `&`, `#`, `+` or spaces no longer break the gallery
  (URLs are percent-encoded).
- Previous jobs list in the UI; pick an old job to browse its gallery again.
- "Show in Explorer" button next to export; re-exporting replaces the export
  folder instead of leaving stale files.
- Elapsed time and ETA while a job runs; "not processed" counter when a job
  is stopped.
- Zero-byte leftover model files from a crashed first run are re-downloaded
  instead of failing model load; interrupted downloads clean up their
  `.part` files and progress entry.
- Immich upload timeout raised to 300 s for large PNGs over slow links.
- Tests: 25 (endpoint tests via FastAPI TestClient, crash-recovery, URL
  encoding, export wipe, retry-queue flake fixed with a threaded mock).

## 1.0.0 — 2026-10-03

First release.

- Batch restore a folder of scans: DeOldify artistic colorization (grayscale
  detected by saturation heuristic), CodeFormer face restoration, optional
  RealESRGAN x2 background upscale.
- Originals are only ever read; restored copies plus JSON sidecar metadata
  land in `results/<job id>/restored/`.
- Browser UI: folder picker (native dialog or typed path), preset radio
  (low / balanced / max fidelity), colorize and upscale toggles, live stage
  and progress, before/after comparison gallery, flagged-photo queue with
  re-run at higher fidelity, cancel.
- QA flags: face-restoration failure (no silent passthrough), face-count
  decrease, sharpness drop over 15%, colorization that stayed gray.
- Export folder per job; Immich push (find-or-create album, upload, retry
  queue for failed uploads).
- Edge cases: corrupt files skipped with a reason and the job continues,
  same-stem collisions get a content-hash suffix, CPU fallback with a
  warning, tiled background pass for large images.
- Vendored CodeFormer facelib with a basicsr shim, and a fastai-free
  inference port of DeOldify (loads ColorizeArtistic_gen.pth strict=True);
  see app/vendor/PROVENANCE.md.
- Tests: real end-to-end run over the LOC Families corpus plus Immich client
  tests against a mock server.
