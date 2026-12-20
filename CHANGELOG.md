# Changelog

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
