"""shoebox — local batch photo-archive restorer.

FastAPI app: start a job over a folder of scanned photos, watch progress,
review the before/after gallery and the QA flag queue, export the restored
set, optionally push it to the user's own Immich server.

Endpoints (all JSON unless noted):
  POST /jobs    {folder, preset, colorize, upscale_bg}   start a batch job
  GET  /status  current or last job, model downloads, device
  GET  /pairs   [{name, before, after, meta, flags}]     gallery data
  POST /export  {job_id}                                 copy restored set out
  POST /immich  {job_id, base_url, api_key, album_name?} push to Immich
  POST /rerun   {job_id, name}                           re-run one photo at
                                                         the next preset
  POST /cancel  {job_id}                                 stop between photos
  GET  /img/before?job_id=&name= /img/after?job_id=&name=
  GET  /pick_folder                                      native folder dialog
  GET  /                                                 the UI
"""

import inspect
import json
import logging
import os
import queue
import shutil
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import __version__, archival, immich, models, pipeline, qa, sheet

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
log = logging.getLogger('shoebox')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / 'results'
WEB_DIR = PROJECT_ROOT / 'web'


@asynccontextmanager
async def lifespan(_app):
    RESULTS_DIR.mkdir(exist_ok=True)
    _load_last_job()
    _ensure_worker()
    yield


app = FastAPI(title='shoebox', version=__version__, lifespan=lifespan,
              description='Free, local, batch photo-archive restorer.')

JOBS = {}            # job_id -> job dict (also mirrored to job.json)
JOBS_LOCK = threading.Lock()
MAX_QUEUED_JOBS = 8
_active_job_id = None
_job_queue: queue.Queue = queue.Queue()
_worker_started = False


def _check_queue_cap() -> int:
    """Enforce the active queue cap; caller must hold JOBS_LOCK."""
    active_count = sum(1 for j in JOBS.values() if j['status'] in ('queued', 'running'))
    if active_count >= MAX_QUEUED_JOBS:
        raise HTTPException(
            409,
            f'too many queued jobs ({MAX_QUEUED_JOBS}) - resume or delete some first',
        )
    return active_count


def _capabilities_payload() -> dict:
    """Report available archival codecs and local ArcFace cache status."""
    codecs = {
        fmt: archival.codec_available(fmt)
        for fmt in ('jpeg', 'png', 'tiff', 'avif', 'jxl')
    }
    arcface_path = qa.find_arcface_model_path()
    return {
        'codecs': codecs,
        'arcface_available': arcface_path is not None,
        'arcface_model': arcface_path.name if arcface_path is not None else None,
    }


def _ensure_worker():
    """One worker for the life of the process — TestClients create a lifespan
    each, and piling up a thread per client is pure waste."""
    global _worker_started
    with JOBS_LOCK:
        if _worker_started:
            return
        _worker_started = True
    threading.Thread(target=_worker, daemon=True).start()


def _worker():
    """Runs queued jobs one at a time, in submission order. A job cancelled
    while still queued is skipped — the re-check under the lock closes the
    race where /cancel lands between dequeue and the status overwrite."""
    while True:
        job, job_dir = _job_queue.get()
        try:
            with pipeline.PIPELINE_LOCK:
                if job['status'] == 'cancelled':
                    _save_job(job, job_dir)
                    continue
                _run_job_thread(job, job_dir)
        except Exception:
            log.exception('worker failed on job %s', job['id'])
        finally:
            _job_queue.task_done()


# ---------------------------------------------------------------- job store

def _job_dir(job_id: str) -> Path:
    return RESULTS_DIR / job_id


def _recompute_summary(job: dict) -> dict:
    flagged = sum(1 for r in job.get('results', []) if r.get('flags'))
    job['summary'] = {
        'restored': len(job.get('results', [])),
        'flagged': flagged,
        'skipped': len(job.get('skipped', [])),
        'cancelled': len(job.get('cancelled', [])),
    }
    return job['summary']


def _save_job(job, job_dir=None):
    """job_dir may be pinned by the caller: the job thread outlives the HTTP
    request that created it, so it must not re-resolve a directory global
    that could have changed between request and write."""
    if job_dir is None:
        job_dir = _job_dir(job['id'])
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {k: v for k, v in job.items() if k not in ('cancel', 'pause')}
    target = job_dir / 'job.json'
    tmp = job_dir / f'job.json.{threading.get_ident()}.tmp'
    tmp.write_text(json.dumps(snapshot, indent=1, default=str), encoding='utf-8')
    os.replace(tmp, target)


def _load_last_job():
    global _active_job_id
    if not RESULTS_DIR.exists():
        return
    candidates = []
    for d in RESULTS_DIR.iterdir():
        meta = d / 'job.json'
        if meta.is_file():
            try:
                candidates.append((meta.stat().st_mtime,
                                   json.loads(meta.read_text(encoding='utf-8'))))
            except (OSError, ValueError):
                continue
    if candidates:
        candidates.sort()
        job = candidates[-1][1]
        job.setdefault('cancel', {'flag': False})
        job.setdefault('pause', {'flag': False})
        if job.get('status') in ('queued', 'running'):
            # the process died mid-job; nothing is running now
            job['status'] = 'interrupted'
            job.setdefault('warnings', []).append(
                'the app was closed while this job was running; photos already '
                'written to restored/ are kept')
        JOBS[job['id']] = job
        _active_job_id = job['id']


def _get_job(job_id: str) -> dict:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is not None:
        return job
    # not in memory (e.g. an older job after a restart): load from disk
    if '/' in job_id or '\\' in job_id or job_id.startswith('.'):
        raise HTTPException(404, f'unknown job {job_id}')
    meta = _job_dir(job_id) / 'job.json'
    if not meta.is_file():
        raise HTTPException(404, f'unknown job {job_id}')
    try:
        loaded = json.loads(meta.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise HTTPException(404, f'job record for {job_id} is unreadable')
    loaded.setdefault('cancel', {'flag': False})
    loaded.setdefault('pause', {'flag': False})
    if loaded.get('status') in ('queued', 'running'):
        loaded['status'] = 'interrupted'
        loaded.setdefault('warnings', []).append(
            'the app was closed while this job was running; photos already '
            'written to restored/ are kept')
    with JOBS_LOCK:
        JOBS[loaded['id']] = loaded
        if _active_job_id is None:
            pass  # _active_job_id tracking only matters for /status
    return loaded


def _latest_job() -> dict:
    with JOBS_LOCK:
        if _active_job_id and _active_job_id in JOBS:
            return JOBS[_active_job_id]
        if JOBS:
            return max(JOBS.values(), key=lambda j: j.get('started', 0))
    raise HTTPException(404, 'no jobs yet — start one from the front page')


# ---------------------------------------------------------------- job runner

def _pipeline_extra_kwargs(job: dict, sidecar_sink=None) -> dict:
    """Build optional archival and ArcFace kwargs only when non-default or supported."""
    extra: dict = {}
    out_fmt = job.get('output_format', 'auto')
    bit_depth = job.get('bit_depth', 8)
    auto_tune_w = bool(job.get('auto_tune_w', False))
    preserve_xmp = job.get('preserve_xmp', True)
    fallback_codec = bool(job.get('fallback_on_missing_codec', False))

    if out_fmt != 'auto':
        extra['output_format'] = out_fmt
    if bit_depth != 8:
        extra['bit_depth'] = bit_depth
    if not preserve_xmp:
        extra['preserve_xmp'] = False
    if fallback_codec:
        extra['fallback_on_missing_codec'] = True
    if auto_tune_w:
        extra['auto_tune_w'] = True
        extra['identity_threshold'] = job.get(
            'identity_threshold', qa.DEFAULT_IDENTITY_THRESHOLD
        )
        if job.get('w_min') is not None:
            extra['w_min'] = job['w_min']
        extra['w_max'] = job.get('w_max', qa.DEFAULT_W_MAX)
        extra['tune_max_steps'] = job.get('tune_max_steps', qa.DEFAULT_TUNE_STEPS)

    if sidecar_sink is not None:
        try:
            params = inspect.signature(pipeline.run_pipeline).parameters
            if 'sidecar_sink' in params:
                extra['sidecar_sink'] = sidecar_sink
        except (TypeError, ValueError):
            pass
    return extra


def _make_sink(job, job_dir):
    """Returns `(sink, sidecar_sink)` writing each finished photo immediately."""
    restored_dir = Path(job_dir) / 'restored'
    restored_dir.mkdir(parents=True, exist_ok=True)
    written_paths: dict[tuple[str, str], Path] = {}

    def sink(name, stem, ext, src_hash, meta, data, exif=None):
        out_path = pipeline.output_name(job_dir, stem, ext, src_hash)
        out_path.write_bytes(data)
        written_paths[(name, src_hash)] = out_path
        sidecar = out_path.parent / (out_path.stem + '.json')
        sidecar.write_text(json.dumps(meta, indent=1), encoding='utf-8')
        job['results'].append({'name': name, 'output': out_path.name,
                               'flags': meta.get('flags', [])})
        job['done'] += 1
        _recompute_summary(job)
        # every photo: job.json is tiny and this is what makes a crash keep
        # the completed set (and resume skip it)
        _save_job(job, job_dir)

    def sidecar_sink(name, stem, ext, src_hash, xmp_bytes):
        out_path = written_paths.get((name, src_hash))
        if out_path is None:
            out_path = restored_dir / f'{stem}_restored{ext}'
        archival.write_xmp_sidecar(out_path, xmp_bytes)

    return sink, sidecar_sink


def _run_job_thread(job, job_dir):
    global _active_job_id
    try:
        folder = Path(job['folder'])
        if job.get('remaining'):
            # resuming a paused job: only what is left over
            paths = [folder / name for name in job['remaining']
                     if (folder / name).is_file()]
        else:
            paths = pipeline.find_images(folder)
        if not paths:
            job['status'] = 'error'
            job['warnings'].append(f'no supported images (jpg/png/tif/bmp/webp) in {folder}')
            return
        job['skipped'] = job.get('skipped', [])
        job['cancelled'] = job.get('cancelled', [])
        job['results'] = job.get('results', [])
        job['done'] = len(job['results'])
        job['total'] = len(job['results']) + len(job['skipped']) + len(paths)
        job['status'] = 'running'
        job['stage'] = 'starting'
        job['remaining'] = []

        sink_fn, sidecar_sink_fn = _make_sink(job, job_dir)
        extra_kwargs = _pipeline_extra_kwargs(job, sidecar_sink=sidecar_sink_fn)
        infos = pipeline.run_pipeline(
            paths, job['preset'], job['colorize'], job['upscale_bg'],
            sink=sink_fn, work_state=job, cancel=job['cancel'],
            pause=job['pause'], **extra_kwargs)

        resumed_anyway = job['pause']['flag'] and not any(
            i['status'] == 'paused' for i in infos)
        if job['cancel']['flag']:
            job['status'] = 'cancelled'
        elif job['pause']['flag'] and not resumed_anyway:
            job['status'] = 'paused'
        else:
            job['status'] = 'done'
            job['remaining'] = []
        for info in infos:
            if info['status'] == 'skipped':
                job['skipped'].append({'name': info['name'], 'reason': info['reason']})
            elif info['status'] == 'cancelled':
                job['cancelled'].append(info['name'])
            elif info['status'] == 'paused':
                job['remaining'].append(info['name'])
        _recompute_summary(job)
        if models.device_warning():
            job['warnings'].insert(0, models.device_warning())
    except Exception as err:
        log.exception('job failed')
        job['status'] = 'error'
        job['warnings'].append(f'job failed: {err}')
    finally:
        job['finished'] = time.time()
        job['stage'] = 'finished'
        models.unload_all()
        _save_job(job, job_dir)


# ---------------------------------------------------------------- endpoints

class JobRequest(BaseModel):
    folder: str
    preset: str = 'balanced'
    colorize: bool = True
    upscale_bg: bool = False
    output_format: str = 'auto'
    bit_depth: int = 8
    auto_tune_w: bool = False
    identity_threshold: float = Field(
        default=qa.DEFAULT_IDENTITY_THRESHOLD, ge=0.0, le=1.0
    )
    w_min: float | None = Field(default=None, ge=0.0, le=1.0)
    w_max: float = Field(default=qa.DEFAULT_W_MAX, ge=0.0, le=1.0)
    tune_max_steps: int = Field(default=qa.DEFAULT_TUNE_STEPS, ge=1, le=20)
    preserve_xmp: bool = True
    fallback_on_missing_codec: bool = False


@app.post('/jobs')
def create_job(req: JobRequest):
    global _active_job_id
    folder = Path(req.folder)
    if not folder.is_dir():
        raise HTTPException(400, f'not a folder: {folder}')
    if req.preset not in pipeline.PRESETS:
        raise HTTPException(400, f'preset must be one of {pipeline.PRESET_ORDER}')
    out_fmt = req.output_format.strip().lower()
    if out_fmt not in archival.SUPPORTED_OUTPUT_FORMATS:
        raise HTTPException(
            400,
            f'output_format must be one of {list(archival.SUPPORTED_OUTPUT_FORMATS)}',
        )
    if req.bit_depth not in (8, 16):
        raise HTTPException(400, 'bit_depth must be 8 or 16')
    effective_w_min = pipeline.PRESETS[req.preset]['w'] if req.w_min is None else req.w_min
    if effective_w_min > req.w_max:
        raise HTTPException(
            400,
            f'effective w_min ({effective_w_min}) must be <= w_max ({req.w_max})',
        )
    if not archival.codec_available(out_fmt) and not req.fallback_on_missing_codec:
        raise HTTPException(
            400,
            f'{out_fmt.upper()} codec is not available; install the optional '
            'Pillow codec plugin or enable fallback_on_missing_codec',
        )
    with JOBS_LOCK:
        queued_behind = _check_queue_cap()
        job = {
            'id': time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6],
            'folder': str(folder),
            'folder_name': folder.name,
            'preset': req.preset,
            'colorize': req.colorize,
            'upscale_bg': req.upscale_bg,
            'output_format': out_fmt,
            'bit_depth': req.bit_depth,
            'auto_tune_w': req.auto_tune_w,
            'identity_threshold': req.identity_threshold,
            'w_min': req.w_min,
            'w_max': req.w_max,
            'tune_max_steps': req.tune_max_steps,
            'preserve_xmp': req.preserve_xmp,
            'fallback_on_missing_codec': req.fallback_on_missing_codec,
            'status': 'queued',
            'stage': 'queued', 'stage_done': 0, 'stage_total': 0,
            'done': 0, 'total': 0,
            'started': time.time(), 'finished': None,
            'device': models.device_name(),
            'device_warning': models.device_warning(),
            'warnings': [], 'skipped': [], 'cancelled': [], 'results': [],
            'remaining': [],
            'cancel': {'flag': False},
            'pause': {'flag': False},
            'version': __version__,
        }
        JOBS[job['id']] = job
        _active_job_id = job['id']
    job_dir = _job_dir(job['id'])
    _save_job(job, job_dir)
    _job_queue.put((job, job_dir))
    return {'job_id': job['id'], 'status': job['status'],
            'queued_behind': queued_behind}


@app.get('/status')
def status(job_id: str = None):
    try:
        job = _get_job(job_id) if job_id else _latest_job()
    except HTTPException:
        job = None
    payload = {
        'version': __version__,
        'device': models.device_name(),
        'device_warning': models.device_warning(),
        'downloading': models.download_status(),
        'capabilities': _capabilities_payload(),
        'job': job,
    }
    return JSONResponse(payload)


class RerunRequest(BaseModel):
    job_id: str
    name: str


@app.post('/rerun')
def rerun(req: RerunRequest):
    job = _get_job(req.job_id)
    if job['status'] in ('queued', 'running'):
        raise HTTPException(409, 'a job is running; re-run after it finishes')
    src = Path(job['folder']) / req.name
    if not src.is_file():
        raise HTTPException(404, f'{req.name} not found in {job["folder"]}')
    entry = next((r for r in job['results'] if r['name'] == req.name), None)
    sidecar = None
    if entry:
        sc = _job_dir(job['id']) / 'restored' / (Path(entry['output']).stem + '.json')
        if sc.exists():
            sidecar = json.loads(sc.read_text(encoding='utf-8'))
    current_preset = (sidecar or {}).get('preset', job['preset'])
    new_preset = pipeline.next_preset(current_preset)
    if new_preset == current_preset:
        raise HTTPException(400, 'already at the highest-fidelity preset')
    with pipeline.PIPELINE_LOCK:
        old_output = entry['output'] if entry else None
        written = {}

        def sink(name, stem, ext, src_hash, meta, data, exif=None):
            job_dir = _job_dir(job['id'])
            out_path = pipeline.output_name(job_dir, stem, ext, src_hash)
            out_path.write_bytes(data)
            (job_dir / 'restored' / (out_path.stem + '.json')).write_text(
                json.dumps(meta, indent=1), encoding='utf-8')
            written.update({
                'output': out_path.name,
                'out_path': out_path,
                'flags': meta.get('flags', []),
            })

        def sidecar_sink(name, stem, ext, src_hash, xmp_bytes):
            out_path = written.get('out_path')
            if out_path is not None:
                archival.write_xmp_sidecar(out_path, xmp_bytes)

        extra_kwargs = _pipeline_extra_kwargs(job, sidecar_sink=sidecar_sink)
        try:
            infos = pipeline.run_pipeline([src], new_preset, job['colorize'],
                                          job['upscale_bg'], sink=sink,
                                          **extra_kwargs)
        finally:
            models.unload_all()
        info = infos[0]
        if info['status'] != 'done':
            raise HTTPException(500,
                                f're-run failed: {info.get("reason", "processing failed")}')
        job_dir = _job_dir(job['id'])
        if old_output and old_output != written['output']:
            (job_dir / 'restored' / old_output).unlink(missing_ok=True)
            (job_dir / 'restored' / (Path(old_output).stem + '.json')).unlink(missing_ok=True)
            (job_dir / 'restored' / (Path(old_output).stem + '.xmp')).unlink(missing_ok=True)
        new_entry = {'name': req.name, 'output': written['output'],
                     'flags': written['flags']}
        if entry:
            job['results'].remove(entry)
        job['results'].append(new_entry)
        _recompute_summary(job)
        job['rerun'] = {'name': req.name, 'from': current_preset, 'to': new_preset,
                        'at': time.time()}
        _save_job(job, job_dir)
        return {'name': req.name, 'preset': new_preset, 'output': written['output'],
                'flags': written['flags']}


class CancelRequest(BaseModel):
    job_id: str


@app.post('/cancel')
def cancel(req: CancelRequest):
    job = _get_job(req.job_id)
    if job['status'] == 'queued':
        # the flag matters even here: the worker may have already dequeued
        # this job and be about to overwrite the status with 'running'
        job['cancel']['flag'] = True
        job['status'] = 'cancelled'
        job['summary'] = {'restored': 0, 'flagged': 0, 'skipped': 0, 'cancelled': 0}
        _save_job(job)
        return {'job_id': job['id'], 'status': 'cancelled'}
    if job['status'] != 'running':
        raise HTTPException(409, f'cannot cancel a {job["status"]} job')
    job['cancel']['flag'] = True
    return {'job_id': job['id'], 'status': job['status']}


class PauseRequest(BaseModel):
    job_id: str


@app.post('/pause')
def pause(req: PauseRequest):
    job = _get_job(req.job_id)
    if job['status'] != 'running':
        raise HTTPException(409, f'cannot pause a {job["status"]} job')
    job['pause']['flag'] = True
    return {'job_id': job['id'], 'status': 'pausing'}


@app.post('/resume')
def resume(req: PauseRequest):
    global _active_job_id
    job = _get_job(req.job_id)
    with JOBS_LOCK:
        if job['id'] not in JOBS:
            raise HTTPException(404, f'unknown job {req.job_id}')
        if job['status'] not in ('paused', 'interrupted'):
            raise HTTPException(409, f'cannot resume a {job["status"]} job')
        _check_queue_cap()
        if not job.get('remaining'):
            # interrupted by a crash or restart: outstanding = sources with no
            # result and no skip record
            folder = Path(job['folder'])
            handled = ({r['name'] for r in job.get('results', [])}
                       | {s['name'] for s in job.get('skipped', [])}
                       | set(job.get('cancelled', [])))
            job['remaining'] = [p.name for p in pipeline.find_images(folder)
                                if p.name not in handled]
        if not job['remaining']:
            raise HTTPException(400, 'nothing left to resume — every photo was processed')
        job['status'] = 'queued'
        job['stage'] = 'queued'
        job['pause'] = {'flag': False}
        job['cancel'] = {'flag': False}
        job['finished'] = None
        _active_job_id = job['id']
        job_dir = _job_dir(job['id'])
        remaining_count = len(job['remaining'])
        _save_job(job, job_dir)
    _job_queue.put((job, job_dir))
    return {'job_id': job['id'], 'status': 'queued',
            'remaining': remaining_count}


class DeleteRequest(BaseModel):
    job_id: str


@app.post('/delete')
def delete_job(req: DeleteRequest):
    job = _get_job(req.job_id)
    if job['status'] in ('queued', 'running', 'pausing'):
        raise HTTPException(409, 'stop the job before deleting it')
    global _active_job_id
    with JOBS_LOCK:
        JOBS.pop(job['id'], None)
        if _active_job_id == job['id']:
            _active_job_id = None
    shutil.rmtree(_job_dir(job['id']), ignore_errors=True)
    return {'deleted': job['id']}


@app.get('/pairs')
def pairs(job_id: str = None):
    from urllib.parse import quote
    job = _get_job(job_id) if job_id else _latest_job()
    job_dir = _job_dir(job['id'])
    restored_dir = job_dir / 'restored'
    folder = Path(job['folder'])
    out = []
    missing_before = 0
    for entry in job.get('results', []):
        sidecar_path = restored_dir / (Path(entry['output']).stem + '.json')
        meta = {}
        if sidecar_path.exists():
            try:
                meta = json.loads(sidecar_path.read_text(encoding='utf-8'))
            except ValueError:
                meta = {'errors': ['sidecar unreadable']}
        src_name = Path(entry['name']).name
        has_before = (folder / src_name).is_file()
        if not has_before:
            missing_before += 1
        out_file = restored_dir / Path(entry['output']).name
        ver = f'&v={out_file.stat().st_mtime_ns}' if out_file.is_file() else ''
        out.append({
            'name': entry['name'],
            # quote() not quote_plus: spaces stay readable, & and # are escaped
            'before': (f'/img/before?job_id={job["id"]}&name={quote(src_name)}'
                       if has_before else None),
            'after': f'/img/after?job_id={job["id"]}&name={quote(Path(entry["output"]).name)}{ver}',
            'flags': entry['flags'],
            'meta': meta,
        })
    out.sort(key=lambda p: p['name'].lower())
    return {'job_id': job['id'], 'folder': str(folder), 'pairs': out,
            'summary': job.get('summary'), 'missing_before': missing_before}


@app.get('/img/before')
def img_before(job_id: str, name: str):
    job = _get_job(job_id)
    safe = Path(name).name  # no traversal
    allowed = {r['name'] for r in job.get('results', [])} | \
              {s['name'] for s in job.get('skipped', [])}
    path = Path(job['folder']) / safe
    if safe not in allowed or not path.is_file():
        raise HTTPException(404, 'no such source photo in this job')
    return FileResponse(path)


@app.get('/img/after')
def img_after(job_id: str, name: str):
    job = _get_job(job_id)
    safe = Path(name).name
    path = _job_dir(job['id']) / 'restored' / safe
    allowed = {r['output'] for r in job.get('results', [])}
    if safe not in allowed or not path.is_file():
        raise HTTPException(404, 'no such restored photo in this job')
    return FileResponse(path)


class ExportRequest(BaseModel):
    job_id: str


@app.post('/export')
def export(req: ExportRequest):
    job = _get_job(req.job_id)
    job_dir = _job_dir(job['id'])
    restored_dir = job_dir / 'restored'
    export_dir = job_dir / 'export'
    if export_dir.exists():
        # a previous export may hold files a re-run has replaced
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for entry in job.get('results', []):
        src = restored_dir / entry['output']
        if src.is_file():
            shutil.copy2(src, export_dir / entry['output'])
            sidecar = src.parent / (Path(entry['output']).stem + '.json')
            if sidecar.is_file():
                shutil.copy2(sidecar, export_dir / sidecar.name)
            xmp_sidecar = archival.find_xmp_sidecar(src)
            if xmp_sidecar is not None:
                shutil.copy2(xmp_sidecar, export_dir / xmp_sidecar.name)
            copied += 1
    contact_sheet = job_dir / 'contact-sheet.pdf'
    if contact_sheet.is_file():
        shutil.copy2(contact_sheet, export_dir / contact_sheet.name)
    return {'exported': copied, 'to': str(export_dir)}


@app.get('/jobs')
def jobs_history():
    """Every job on disk, newest first, for the UI's history dropdown."""
    items = []
    if RESULTS_DIR.exists():
        for d in RESULTS_DIR.iterdir():
            meta = d / 'job.json'
            if not meta.is_file():
                continue
            try:
                j = json.loads(meta.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            items.append({
                'id': j.get('id', d.name),
                'folder': j.get('folder'),
                'folder_name': j.get('folder_name'),
                'status': j.get('status'),
                'started': j.get('started'),
                'summary': j.get('summary'),
            })
    items.sort(key=lambda x: x.get('started') or 0, reverse=True)
    return {'jobs': items}


class RevealRequest(BaseModel):
    job_id: str
    target: str = 'export'  # 'export' or 'restored'


@app.post('/reveal')
def reveal(req: RevealRequest):
    """Open a job's folder in the system file manager (path pinned under results/)."""
    import subprocess
    import sys
    if req.target not in ('export', 'restored'):
        raise HTTPException(400, "target must be 'export' or 'restored'")
    job = _get_job(req.job_id)
    job_dir = _job_dir(job['id']).resolve()
    target = (job_dir / req.target).resolve()
    if not target.is_relative_to(job_dir):
        raise HTTPException(400, 'bad target')
    if not target.is_dir():
        raise HTTPException(404, f'{req.target} folder does not exist yet')
    cmd = 'explorer' if sys.platform == 'win32' else ('open' if sys.platform == 'darwin' else 'xdg-open')
    subprocess.Popen([cmd, str(target)])
    return {'opened': str(target)}


class ImmichRequest(BaseModel):
    job_id: str
    base_url: str
    api_key: str = Field(min_length=1, description='Immich API key')
    album_name: str = None


@app.post('/immich')
def immich_push(req: ImmichRequest):
    job = _get_job(req.job_id)
    job_dir = _job_dir(job['id'])
    files = [job_dir / 'restored' / r['output'] for r in job.get('results', [])]
    files = [f for f in files if f.is_file()]
    if not files:
        raise HTTPException(400, 'nothing restored yet for this job')
    album_name = req.album_name or f'Restored {job["folder_name"]}'
    client = immich.ImmichClient(req.base_url, req.api_key)
    try:
        uploaded, already, queued, added = immich.push_to_immich(
            client, files, album_name, job_dir / 'immich_queue.json')
    except immich.ImmichError as err:
        raise HTTPException(502, str(err))
    return {'album': album_name, 'uploaded': uploaded, 'already_in_album': already,
            'retry_queued': queued, 'added_to_album': added}


class ContactSheetRequest(BaseModel):
    job_id: str


@app.post('/contactsheet')
def contactsheet(req: ContactSheetRequest):
    job = _get_job(req.job_id)
    job_dir = _job_dir(job['id'])
    restored_dir = job_dir / 'restored'
    files = [restored_dir / r['output'] for r in job.get('results', [])]
    files = [f for f in files if f.is_file()]
    if not files:
        raise HTTPException(400, 'nothing restored yet for this job')
    out = job_dir / 'contact-sheet.pdf'
    pages = sheet.build(files, out)
    return {'pages': pages, 'photos': len(files), 'to': str(out)}


@app.get('/sample_folder')
def sample_folder():
    """The bundled public-domain sample photos, for a first try."""
    folder = PROJECT_ROOT / 'examples' / 'loc-families'
    if not folder.is_dir():
        raise HTTPException(404, 'sample folder not found')
    return {'folder': str(folder)}


@app.get('/pick_folder')
def pick_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        path = filedialog.askdirectory(title='Choose the folder of scans to restore')
        root.destroy()
        return {'folder': path or None}
    except Exception as err:  # no display / tkinter missing
        raise HTTPException(503, f'folder dialog unavailable ({err}); type the path instead')


@app.get('/')
def index():
    return FileResponse(WEB_DIR / 'index.html')


def main():
    import os
    import threading
    import uvicorn
    port = int(os.environ.get('SHOEBOX_PORT', '8545'))
    # SelectorEventLoop avoids the Windows proactor ConnectionResetError spam
    # when browsers drop image range requests
    threading.Timer(1.2, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    try:
        uvicorn.run(app, host='127.0.0.1', port=port,
                    loop='asyncio:SelectorEventLoop', log_level='info')
    except SystemExit:
        # uvicorn logs the bind error itself and sys.exit()s
        print(f'\nPort {port} is already in use — shoebox is probably already '
              f'running. Open http://127.0.0.1:{port} in your browser, or set '
              'SHOEBOX_PORT to another port.')
        return
    except OSError as err:
        if '10048' in str(err) or 'address already in use' in str(err).lower():
            print(f'\nPort {port} is already in use — shoebox is probably '
                  f'already running. Open http://127.0.0.1:{port} in your '
                  'browser, or set SHOEBOX_PORT to another port.')
            return
        raise


if __name__ == '__main__':
    main()
