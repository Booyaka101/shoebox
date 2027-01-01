"""Endpoint tests with FastAPI's TestClient against an isolated results dir.

No models are loaded here: the heavy pipeline is monkeypatched where a job
would run, and the rest exercises routing, validation, recovery and export
on real files.
"""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app import sheet


@pytest.fixture()
def client(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    results.mkdir()
    monkeypatch.setattr(app_main, 'RESULTS_DIR', results)
    monkeypatch.setattr(app_main, 'JOBS', {})
    monkeypatch.setattr(app_main, '_active_job_id', None)
    # never let a test touch the GPU pipeline
    monkeypatch.setattr(app_main.pipeline, 'run_pipeline', _fake_run_pipeline)
    with TestClient(app_main.app) as c:
        yield c


def _fake_run_pipeline(paths, preset, colorize, upscale_bg, sink,
                       work_state=None, cancel=None, pause=None):
    import time
    import numpy as np
    import cv2
    out = []
    for i, p in enumerate(paths):
        if work_state is not None:
            work_state['stage'] = 'restoring faces'
            work_state['stage_done'] = i
            work_state['stage_total'] = len(paths)
            work_state['current'] = p.name
        if p.name.startswith('broken'):
            out.append({'name': p.name, 'status': 'skipped', 'src_hash': 'f' * 64,
                        'reason': 'unreadable: fake'})
            continue
        if pause and pause.get('flag'):
            out.append({'name': p.name, 'status': 'paused', 'src_hash': 'f' * 64})
            continue
        if cancel and cancel.get('flag'):
            out.append({'name': p.name, 'status': 'cancelled', 'src_hash': 'f' * 64})
            continue
        time.sleep(0.25)  # wide enough window for pause/cancel tests to land
        img = np.zeros((8, 8, 3), dtype='uint8')
        img[2:6, 2:6] = (0, 128, 255)
        meta = {
            'source_hash': 'f' * 64, 'models': {'colorize': None,
            'face_restore': 'x', 'bg_upscale': None}, 'preset': preset,
            'w': 0.5, 'w_final': 0.5, 'face_count_in': 0, 'face_count_out': 0,
            'sharpness_in': 1.0, 'sharpness_out': 1.0, 'errors': [], 'flags': [],
        }
        ok, buf = cv2.imencode('.png', img)
        sink(p.name, p.stem, '.png', 'f' * 64, meta, buf.tobytes())
        out.append({'name': p.name, 'status': 'done', 'src_hash': 'f' * 64,
                    'meta': meta})
    return out


def _fake_folder(tmp_path):
    folder = tmp_path / 'scans'
    folder.mkdir(exist_ok=True)
    (folder / 'a.jpg').write_bytes(b'x' * 10)
    return folder


def test_create_job_rejects_missing_folder(client):
    r = client.post('/jobs', json={'folder': 'Z:\\definitely\\not\\here'})
    assert r.status_code == 400
    assert 'not a folder' in r.json()['detail']


def test_create_job_rejects_bad_preset(client, tmp_path):
    folder = _fake_folder(tmp_path)
    r = client.post('/jobs', json={'folder': str(folder), 'preset': 'turbo'})
    assert r.status_code == 400


def test_job_runs_and_pairs_are_url_encoded(client, tmp_path):
    folder = tmp_path / 'scans'
    folder.mkdir()
    # a name that would break a naive query string
    (folder / 'Oma & Opa 1961.jpg').write_bytes(b'x' * 10)
    r = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'})
    assert r.status_code == 200
    job_id = r.json()['job_id']
    deadline = time.time() + 15
    while time.time() < deadline:
        status = client.get('/status').json()['job']['status']
        if status in ('done', 'error', 'cancelled'):
            break
        time.sleep(0.1)
    assert status == 'done'
    pairs = client.get('/pairs', params={'job_id': job_id}).json()['pairs']
    assert len(pairs) == 1
    assert '%26' in pairs[0]['before'], 'the & in the filename must be percent-encoded'
    img = client.get(pairs[0]['before'])
    assert img.status_code == 200
    img = client.get(pairs[0]['after'])
    assert img.status_code == 200


def test_interrupted_job_marked_on_startup(client, tmp_path):
    results = Path(app_main.RESULTS_DIR)
    job_dir = results / '20260101-000000-deadbe'
    job_dir.mkdir()
    (job_dir / 'job.json').write_text(json.dumps({
        'id': '20260101-000000-deadbe', 'folder': str(tmp_path),
        'folder_name': 'scans', 'status': 'running', 'started': 1.0,
        'results': [], 'skipped': [], 'warnings': [],
    }))
    app_main._load_last_job()
    job = client.get('/status').json()['job']
    assert job['status'] == 'interrupted'
    assert any('closed' in w for w in job['warnings'])
    # and starting a new job must NOT be rejected with 409
    folder = _fake_folder(tmp_path)
    r = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'})
    assert r.status_code == 200


def test_jobs_history_lists_on_disk_jobs(client, tmp_path):
    results = Path(app_main.RESULTS_DIR)
    for jid, started in (('b-second', 2.0), ('a-first', 1.0)):
        d = results / jid
        d.mkdir()
        (d / 'job.json').write_text(json.dumps({
            'id': jid, 'folder': 'X', 'folder_name': 'X', 'status': 'done',
            'started': started, 'summary': {'restored': 1},
        }))
    jobs = client.get('/jobs').json()['jobs']
    assert [j['id'] for j in jobs] == ['b-second', 'a-first']


def test_export_wipes_stale_files(client, tmp_path):
    folder = _fake_folder(tmp_path)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    deadline = time.time() + 15
    while time.time() < deadline:
        if client.get('/status').json()['job']['status'] == 'done':
            break
        time.sleep(0.1)
    export_dir = Path(app_main.RESULTS_DIR) / job_id / 'export'
    export_dir.mkdir(parents=True)
    stale = export_dir / 'gone_restored.jpg'
    stale.write_bytes(b'stale')
    r = client.post('/export', json={'job_id': job_id})
    assert r.status_code == 200
    assert r.json()['exported'] == 1
    assert not stale.exists(), 'stale export files must not survive a re-export'
    exported = sorted(p.name for p in export_dir.iterdir())
    assert 'a_restored.png' in exported
    assert 'a_restored.json' in exported, 'sidecar metadata should travel with the export'


def test_reveal_rejects_bad_target_and_missing_folder(client, tmp_path):
    folder = _fake_folder(tmp_path)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    deadline = time.time() + 15
    while time.time() < deadline:
        if client.get('/status').json()['job']['status'] == 'done':
            break
        time.sleep(0.1)
    r = client.post('/reveal', json={'job_id': job_id, 'target': '..\\..\\'})
    assert r.status_code == 400
    r = client.post('/reveal', json={'job_id': job_id, 'target': 'nope'})
    assert r.status_code == 400
    # export/ does not exist until an export runs
    r = client.post('/reveal', json={'job_id': job_id, 'target': 'export'})
    assert r.status_code == 404


def test_cancel_of_unknown_job_is_404(client):
    r = client.post('/cancel', json={'job_id': 'nope'})
    assert r.status_code == 404


def _make_folder(client, tmp_path, n):
    folder = tmp_path / f'scans-{n}-{time.time_ns()}'
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f'p{i}.jpg').write_bytes(b'x' * 10)
    return folder


def _wait_status(client, job_id, wanted, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get('/status').json()['job']
        if job and job['id'] == job_id and job['status'] in wanted:
            return job
        jobs = client.get('/jobs').json()['jobs']
        match = next((j for j in jobs if j['id'] == job_id), None)
        if match and match['status'] in wanted:
            return match
        time.sleep(0.05)
    states = [(j['id'], j['status']) for j in
              client.get('/jobs').json()['jobs'][:6]]
    raise AssertionError(f'job {job_id} never reached {wanted}; '
                         f'job states now: {states}')


def test_pause_then_resume_finishes_remaining(client, tmp_path):
    folder = _make_folder(client, tmp_path, 6)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    # wait until at least two photos are through, then pause
    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get('/status').json()['job']
        if job and job['id'] == job_id and (job.get('stage_done') or 0) >= 2:
            break
        time.sleep(0.05)
    r = client.post('/pause', json={'job_id': job_id})
    assert r.status_code == 200
    job = _wait_status(client, job_id, ('paused',))
    assert 1 <= len(job['remaining']) < 6, 'pause should leave unfinished photos'

    r = client.post('/resume', json={'job_id': job_id})
    assert r.status_code == 200
    job = _wait_status(client, job_id, ('done',), timeout=30)
    assert job['summary']['restored'] == 6, 'resume must finish the rest'
    assert job['remaining'] == []
    pairs = client.get('/pairs', params={'job_id': job_id}).json()['pairs']
    assert len(pairs) == 6


def test_second_job_queues_and_runs_in_order(client, tmp_path):
    f1 = _make_folder(client, tmp_path, 3)
    f2 = _make_folder(client, tmp_path, 2)
    first = client.post('/jobs', json={'folder': str(f1), 'preset': 'low'}).json()['job_id']
    second = client.post('/jobs', json={'folder': str(f2), 'preset': 'low'}).json()
    assert second['status'] == 'queued', 'second job must queue, not 409'
    _wait_status(client, first, ('done',), timeout=30)
    job2 = _wait_status(client, second['job_id'], ('done',), timeout=30)
    assert job2['summary']['restored'] == 2


def test_cancel_queued_or_running_job(client, tmp_path):
    folder = _make_folder(client, tmp_path, 6)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    cancel_resp = client.post('/cancel', json={'job_id': job_id})
    assert cancel_resp.status_code == 200, (
        f'cancel itself failed: {cancel_resp.status_code} {cancel_resp.text}')
    try:
        job = _wait_status(client, job_id, ('cancelled',), timeout=30)
    except AssertionError as err:
        entry = app_main.JOBS.get(job_id)
        raise AssertionError(
            f'{err}; JOBS entry: status={entry and entry["status"]} '
            f'cancel_flag={entry and entry["cancel"].get("flag")}')
    assert job['summary']['restored'] < 6, 'cancelled job should not process everything'


def test_delete_job_removes_files(client, tmp_path):
    folder = _make_folder(client, tmp_path, 2)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    _wait_status(client, job_id, ('done',), timeout=30)
    job_dir = Path(app_main.RESULTS_DIR) / job_id
    assert job_dir.is_dir()
    r = client.post('/delete', json={'job_id': job_id})
    assert r.status_code == 200
    assert not job_dir.exists()
    assert client.get('/pairs', params={'job_id': job_id}).status_code == 404
    r = client.post('/delete', json={'job_id': job_id})
    assert r.status_code == 404


def test_delete_running_job_is_409(client, tmp_path):
    folder = _make_folder(client, tmp_path, 6)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get('/status').json()['job']
        if job and job['id'] == job_id and job['status'] == 'running':
            break
        time.sleep(0.05)
    r = client.post('/delete', json={'job_id': job_id})
    assert r.status_code == 409
    client.post('/cancel', json={'job_id': job_id})
    _wait_status(client, job_id, ('cancelled',), timeout=30)


def test_contactsheet_builds_pdf(client, tmp_path):
    folder = _make_folder(client, tmp_path, 3)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    _wait_status(client, job_id, ('done',), timeout=30)
    r = client.post('/contactsheet', json={'job_id': job_id})
    assert r.status_code == 200
    assert r.json()['pages'] == 1 and r.json()['photos'] == 3
    pdf = Path(app_main.RESULTS_DIR) / job_id / 'contact-sheet.pdf'
    assert pdf.read_bytes()[:5] == b'%PDF-'


def test_contactsheet_empty_job_is_400(client, tmp_path):
    # a folder whose only file is unreadable: nothing restored, no sheet
    folder = tmp_path / 'empty-scans'
    folder.mkdir()
    (folder / 'broken.jpg').write_bytes(b'junk')
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    deadline = time.time() + 15
    while time.time() < deadline:
        job = client.get('/status', params={'job_id': job_id}).json()['job']
        if job['status'] in ('done', 'error'):
            break
        time.sleep(0.05)
    r = client.post('/contactsheet', json={'job_id': job_id})
    assert r.status_code == 400


def test_old_job_opens_after_restart(client, tmp_path):
    """Two jobs on disk, then a 'restart' (fresh JOBS, only the newest
    reloaded): the older job must still open from disk."""
    shared = tmp_path / 'results'
    shared.mkdir(exist_ok=True)  # the client fixture already created it
    folder_a = tmp_path / 'a'
    folder_a.mkdir()
    (folder_a / 'old.jpg').write_bytes(b'x' * 10)
    folder_b = tmp_path / 'b'
    folder_b.mkdir()
    (folder_b / 'new.jpg').write_bytes(b'y' * 10)

    import unittest.mock as mock
    with mock.patch.object(app_main, 'RESULTS_DIR', shared), \
         mock.patch.object(app_main, 'JOBS', {}), \
         mock.patch.object(app_main, '_active_job_id', None), \
         TestClient(app_main.app) as c:
        old_id = c.post('/jobs', json={'folder': str(folder_a), 'preset': 'low'}).json()['job_id']
        _wait_status(c, old_id, ('done',), timeout=30)
        new_id = c.post('/jobs', json={'folder': str(folder_b), 'preset': 'low'}).json()['job_id']
        _wait_status(c, new_id, ('done',), timeout=30)

    # 'restart': empty in-memory state; startup reloads only the newest job
    with mock.patch.object(app_main, 'RESULTS_DIR', shared), \
         mock.patch.object(app_main, 'JOBS', {}), \
         mock.patch.object(app_main, '_active_job_id', None), \
         TestClient(app_main.app) as c2:
        latest = c2.get('/status').json()['job']['id']
        assert latest == new_id
        # the older job is NOT in memory — disk fallback must serve it
        r = c2.get('/pairs', params={'job_id': old_id})
        assert r.status_code == 200, 'history must survive a restart'
        assert r.json()['pairs'][0]['name'] == 'old.jpg'
        st = c2.get('/status', params={'job_id': old_id}).json()['job']
        assert st['id'] == old_id


def test_resume_interrupted_job_processes_the_rest(client, tmp_path):
    """Crash mid-job: the interrupted job (reloaded from disk) resumes and
    processes exactly the photos that never finished."""
    import unittest.mock as mock
    shared = tmp_path / 'results'
    job_dir = shared / '20260101-000000-cafe01'
    (job_dir / 'restored').mkdir(parents=True)
    folder = tmp_path / 'scans'
    folder.mkdir()
    for i in range(4):
        (folder / f'r{i}.jpg').write_bytes(b'x' * 10)

    # hand-craft the crashed state: 2 of 4 photos were done when it died
    done = [{'name': f'r{i}.jpg', 'output': f'r{i}_restored.png', 'flags': []}
            for i in range(2)]
    (job_dir / 'job.json').write_text(json.dumps({
        'id': job_dir.name, 'folder': str(folder), 'folder_name': 'scans',
        'preset': 'low', 'colorize': True, 'upscale_bg': False,
        'status': 'running', 'started': 1.0, 'done': 2, 'total': 4,
        'results': done, 'skipped': [], 'cancelled': [], 'warnings': [],
        'summary': {'restored': 2, 'flagged': 0, 'skipped': 0, 'cancelled': 0},
    }))
    for i in range(2):
        (job_dir / 'restored' / f'r{i}_restored.png').write_bytes(b'png')

    with mock.patch.object(app_main, 'RESULTS_DIR', shared), \
         mock.patch.object(app_main, 'JOBS', {}), \
         mock.patch.object(app_main, '_active_job_id', None), \
         TestClient(app_main.app) as c:
        job = c.get('/status', params={'job_id': job_dir.name}).json()['job']
        assert job['status'] == 'interrupted'
        r = c.post('/resume', json={'job_id': job_dir.name})
        assert r.status_code == 200, r.text
        job = _wait_status(c, job_dir.name, ('done',), timeout=30)
        assert job['summary']['restored'] == 4, 'resume must finish every photo'
        assert job['remaining'] == []


def test_get_job_rejects_traversal_ids(client):
    for bad in ('../x', 'a\\b', '.hidden'):
        assert client.get('/pairs', params={'job_id': bad}).status_code == 404


def test_reveal_rejects_traversal_job_id(client):
    for bad in ('../x', 'a\\b', '.hidden'):
        r = client.post('/reveal', json={'job_id': bad, 'target': 'export'})
        assert r.status_code == 404


def test_export_includes_contact_sheet_when_present(client, tmp_path):
    folder = _fake_folder(tmp_path)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    _wait_status(client, job_id, ('done',), timeout=30)
    assert client.post('/contactsheet', json={'job_id': job_id}).status_code == 200
    r = client.post('/export', json={'job_id': job_id})
    assert r.status_code == 200
    export_dir = Path(app_main.RESULTS_DIR) / job_id / 'export'
    assert (export_dir / 'contact-sheet.pdf').is_file()


def test_rerun_updates_summary_and_pairs_cache_buster(client, tmp_path, monkeypatch):
    import cv2
    import numpy as np

    folder = _fake_folder(tmp_path)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    _wait_status(client, job_id, ('done',), timeout=30)

    # Mark the single result as flagged so rerun clears it
    job = app_main.JOBS[job_id]
    job['results'][0]['flags'] = ['sharpness dropped more than 15%']
    job['summary']['flagged'] = 1

    def _clean_rerun(paths, preset, colorize, upscale_bg, sink, **kwargs):
        img = np.zeros((8, 8, 3), dtype='uint8')
        meta = {
            'source_hash': 'f' * 64, 'models': {'colorize': None,
            'face_restore': 'x', 'bg_upscale': None}, 'preset': preset,
            'w': 0.5, 'w_final': 0.5, 'face_count_in': 0, 'face_count_out': 0,
            'sharpness_in': 1.0, 'sharpness_out': 1.0, 'errors': [], 'flags': [],
        }
        ok, buf = cv2.imencode('.png', img)
        sink(paths[0].name, paths[0].stem, '.png', 'f' * 64, meta, buf.tobytes())
        return [{'name': paths[0].name, 'status': 'done', 'src_hash': 'f' * 64, 'meta': meta}]

    monkeypatch.setattr(app_main.pipeline, 'run_pipeline', _clean_rerun)
    r = client.post('/rerun', json={'job_id': job_id, 'name': 'a.jpg'})
    assert r.status_code == 200
    assert r.json()['preset'] == 'balanced'
    st = client.get('/status', params={'job_id': job_id}).json()['job']
    assert st['summary']['flagged'] == 0
    pairs = client.get('/pairs', params={'job_id': job_id}).json()['pairs']
    assert '&v=' in pairs[0]['after']


def test_saved_job_omits_pause_and_resume_preserves_total(client, tmp_path):
    folder = _make_folder(client, tmp_path, 4)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get('/status', params={'job_id': job_id}).json()['job']
        if job and (job.get('stage_done') or 0) >= 1:
            break
        time.sleep(0.05)
    client.post('/pause', json={'job_id': job_id})
    _wait_status(client, job_id, ('paused',), timeout=20)
    saved = json.loads((Path(app_main.RESULTS_DIR) / job_id / 'job.json').read_text(encoding='utf-8'))
    assert 'pause' not in saved and 'cancel' not in saved

    client.post('/resume', json={'job_id': job_id})
    done_job = _wait_status(client, job_id, ('done',), timeout=30)
    assert done_job['total'] == 4
    assert done_job['summary']['restored'] == 4


def test_save_job_is_atomic_and_leaves_no_tmp_files(client, tmp_path):
    job_dir = Path(app_main.RESULTS_DIR) / 'atomic-check'
    job = {'id': 'atomic-check', 'status': 'done', 'results': [],
           'cancel': {'flag': False}, 'pause': {'flag': False}}
    app_main._save_job(job, job_dir)
    assert (job_dir / 'job.json').is_file()
    assert not list(job_dir.glob('*.tmp'))


def test_pairs_handles_missing_source_folder(client, tmp_path):
    folder = _fake_folder(tmp_path)
    job_id = client.post('/jobs', json={'folder': str(folder), 'preset': 'low'}).json()['job_id']
    _wait_status(client, job_id, ('done',), timeout=30)
    # Simulate unplugged drive or deleted temp folder
    (folder / 'a.jpg').unlink()
    r = client.get('/pairs', params={'job_id': job_id})
    assert r.status_code == 200
    body = r.json()
    assert body['missing_before'] == 1
    assert body['pairs'][0]['before'] is None
    assert body['pairs'][0]['after'].startswith('/img/after?')


def test_status_exposes_capabilities_and_ui_controls_wired(client):
    r = client.get('/status')
    assert r.status_code == 200
    caps = r.json()['capabilities']
    assert set(caps['codecs']) == {'jpeg', 'png', 'tiff', 'avif', 'jxl'}
    assert caps['codecs']['jpeg'] is True
    assert caps['codecs']['png'] is True
    assert caps['codecs']['tiff'] is True
    assert isinstance(caps['arcface_available'], bool)

    html = client.get('/').text
    for token in (
        'id="output_format"',
        'id="bit_depth_8"',
        'id="bit_depth_16"',
        'id="preserve_xmp"',
        'id="fallback_on_missing_codec"',
        'id="auto_tune_w"',
        'id="identity_threshold"',
        'id="w_min"',
        'id="w_max"',
        'id="tune_max_steps"',
        'output_format: outFmt',
        'bit_depth: bitDepth',
        'preserve_xmp: preserveXmp',
        'fallback_on_missing_codec: fallbackCodec',
        'auto_tune_w: autoTune',
        'identity_threshold: idThreshold',
        'w_min: wMin',
        'w_max: wMax',
        'tune_max_steps: maxSteps',
        'identity drift',
        'id="lb_meta"',
    ):
        assert token in html, f'missing expected UI token: {token}'


def test_create_job_validates_effective_w_min_against_w_max(client, tmp_path):
    folder = _fake_folder(tmp_path)
    # preset='max' has w=0.9, so w_min=None with w_max=0.8 must return 400
    r = client.post('/jobs', json={
        'folder': str(folder),
        'preset': 'max',
        'w_min': None,
        'w_max': 0.8,
    })
    assert r.status_code == 400
    assert '0.9' in r.json()['detail']

    # Explicit w_min below w_max is allowed even on preset='max'
    r_ok = client.post('/jobs', json={
        'folder': str(folder),
        'preset': 'max',
        'w_min': 0.4,
        'w_max': 0.8,
    })
    assert r_ok.status_code == 200
    _wait_status(client, r_ok.json()['job_id'], ('done',), timeout=15)


def test_resume_enforces_lock_queue_cap_and_updates_active_job(client, tmp_path, monkeypatch):
    import concurrent.futures

    folder = _make_folder(client, tmp_path, 3)
    # Prevent the worker from draining jobs while we verify queue cap accounting
    monkeypatch.setattr(app_main._job_queue, 'put', lambda _item: None)

    for i in range(app_main.MAX_QUEUED_JOBS):
        jid = f'active-{i}'
        app_main.JOBS[jid] = {
            'id': jid,
            'folder': str(folder),
            'folder_name': folder.name,
            'status': 'queued',
            'started': float(i),
            'results': [],
            'skipped': [],
            'cancelled': [],
            'remaining': ['p0.jpg'],
            'warnings': [],
        }

    paused_a = {
        'id': 'paused-a',
        'folder': str(folder),
        'folder_name': folder.name,
        'status': 'paused',
        'started': 10.0,
        'results': [],
        'skipped': [],
        'cancelled': [],
        'remaining': ['p0.jpg'],
        'warnings': [],
        'cancel': {'flag': False},
        'pause': {'flag': True},
    }
    paused_b = dict(paused_a, id='paused-b', started=11.0, remaining=['p1.jpg'])
    app_main.JOBS['paused-a'] = paused_a
    app_main.JOBS['paused-b'] = paused_b

    # Full queue (8 active) rejects /resume with 409
    assert client.post('/resume', json={'job_id': 'paused-a'}).status_code == 409

    # Free exactly one slot and race two /resume calls concurrently
    app_main.JOBS['active-0']['status'] = 'done'
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(client.post, '/resume', json={'job_id': 'paused-a'})
        f2 = pool.submit(client.post, '/resume', json={'job_id': 'paused-b'})
        statuses = sorted([f1.result().status_code, f2.result().status_code])
    assert statuses == [200, 409]

    winner = 'paused-a' if app_main.JOBS['paused-a']['status'] == 'queued' else 'paused-b'
    assert app_main._active_job_id == winner
    assert client.get('/status').json()['job']['id'] == winner

    # Racing two /resume calls on the same paused job also allows only one winner
    app_main.JOBS['active-1']['status'] = 'done'
    loser = 'paused-b' if winner == 'paused-a' else 'paused-a'
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(client.post, '/resume', json={'job_id': loser})
        f2 = pool.submit(client.post, '/resume', json={'job_id': loser})
        same_statuses = sorted([f1.result().status_code, f2.result().status_code])
    assert same_statuses == [200, 409]


def test_contactsheet_registers_optional_codecs_and_handles_missing(tmp_path, monkeypatch):
    from PIL import Image, ImageFile

    # 1. Missing codec file is skipped cleanly while writing a valid PDF
    called = []
    orig_register = sheet.archival.register_optional_codecs
    with monkeypatch.context() as mp:
        mp.setattr(
            sheet.archival,
            'register_optional_codecs',
            lambda: (called.append(True), orig_register()),
        )
        good = tmp_path / 'ok.png'
        Image.new('RGB', (16, 16), (30, 120, 200)).save(good)
        fake_avif = tmp_path / 'missing_codec.avif'
        fake_avif.write_bytes(b'not-a-real-avif-without-plugin')
        out_pdf = tmp_path / 'sheet.pdf'
        pages = sheet.build([good, fake_avif], out_pdf)
    assert called == [True]
    assert pages == 1
    assert out_pdf.read_bytes()[:5] == b'%PDF-'

    # 2. Lazy optional plugin registration unlocks opening a custom .jxl image
    opened = []
    registered = []

    class _FakeJxlImageFile(ImageFile.ImageFile):
        format = 'JXL'
        format_description = 'Fake JXL'

        def _open(self):
            opened.append(True)
            self._mode = 'RGB'
            self._size = (16, 16)
            raw = Image.new('RGB', (16, 16), (200, 90, 40)).tobytes()
            self.im = Image.core.new('RGB', (16, 16))
            self.im.frombytes(raw)
            self.tile = []

    prev_open = Image.OPEN.pop('JXL', None)
    prev_ext = Image.EXTENSION.pop('.jxl', None)
    real_try = sheet.archival._try_register_optional_codec
    try:
        def _spy_try(fmt):
            if fmt == 'JXL':
                registered.append(True)
                Image.register_open(
                    'JXL', _FakeJxlImageFile, lambda prefix: prefix.startswith(b'FAKEJXL')
                )
                Image.register_extension('JXL', '.jxl')
            else:
                real_try(fmt)

        monkeypatch.setattr(sheet.archival, '_try_register_optional_codec', _spy_try)
        jxl_file = tmp_path / 'sample.jxl'
        jxl_file.write_bytes(b'FAKEJXL-payload')
        jxl_pdf = tmp_path / 'sheet_jxl.pdf'
        pages = sheet.build([jxl_file], jxl_pdf)
        assert registered == [True]
        assert opened == [True]
        assert pages == 1
        assert jxl_pdf.read_bytes()[:5] == b'%PDF-'
    finally:
        if prev_open is None:
            Image.OPEN.pop('JXL', None)
        else:
            Image.OPEN['JXL'] = prev_open
        if prev_ext is None:
            Image.EXTENSION.pop('.jxl', None)
        else:
            Image.EXTENSION['.jxl'] = prev_ext
