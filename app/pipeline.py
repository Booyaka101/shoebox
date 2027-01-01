"""Per-image restoration pipeline for shoebox.

Copyright (c) Christo Bosch (Booyaka101, cbosch101@gmail.com).

Flow for one photo (originals are only ever opened for reading):

  1. read (unicode-safe via np.fromfile + imdecode with Pillow fallback)
  2. saturation heuristic decides colorization (already-color photos skip it)
  3. DeOldify artistic colorization when needed
  4. CodeFormer face restore through FaceRestoreHelper, with optional
     closed-loop 5-point aligned ArcFace identity auto-tuning over fidelity
     weight w; per-face inference failures are flagged for review
  5. optional RealESRGAN x2 background (tiled), feeding the paste-back like
     inference_codeformer.py does with --bg_upsampler realesrgan
  6. quality metrics, flags, and lossless archival encoding (preserving
     EXIF/XMP/IPTC + restoration provenance), then `sink(name, stem, ext,
     src_hash, meta, data)` hands the caller the encoded output bytes

Memory: only one photo's pixels are alive at a time. Inputs and intermediates
are dropped as soon as a photo's output is handed to the sink, so folder size
does not scale RAM. Cancellation is checked between photos and records the
unprocessed ones as status 'cancelled' rather than failing them.
"""

from __future__ import annotations

import hashlib
import io
import logging
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import __version__, archival, models, qa

log = logging.getLogger(__name__)

PIL_FORMATS = archival.EXT_TO_PIL_FORMAT
ORIENTATION_TAG = archival.ORIENTATION_TAG


def source_exif(path) -> bytes | None:
    """EXIF of the source scan, minus Orientation.

    cv2.imdecode applies the EXIF rotation, so the restored pixels are
    upright; copying the tag would make other tools rotate them again.
    Everything else (dates, camera, GPS) is kept for archives and Immich
    timelines. Returns None for files without EXIF or on any read error.
    """
    return archival.extract_exif(path)


PRESETS = {
    # fidelity_weight: CodeFormer's w dial - higher = stay closer to the
    # original face, lower = let the model take over. render_factor drives
    # DeOldify's colorization resolution (in 16px units).
    'low': {'w': 0.2, 'render_factor': 21},
    'balanced': {'w': 0.5, 'render_factor': 32},
    'max': {'w': 0.9, 'render_factor': 45},
}
PRESET_ORDER = ['low', 'balanced', 'max']

IMAGE_EXTS = {
    '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp', '.avif', '.jxl',
}

PIPELINE_LOCK = threading.Lock()  # one job (or rerun) at a time


def required_metadata_keys():
    return {'source_hash', 'models', 'preset', 'w', 'w_final', 'face_count_in',
            'face_count_out', 'sharpness_in', 'sharpness_out', 'errors', 'flags'}


def find_images(folder: Path):
    """Sorted image files, ignoring macOS metadata junk and prior outputs."""
    files = []
    for p in sorted(Path(folder).iterdir()):
        if not p.is_file() or p.name.startswith('._'):
            continue
        if p.suffix.lower() in IMAGE_EXTS and not p.stem.endswith('_restored'):
            files.append(p)
    return files


def read_image_bgr(path):
    """Unicode-safe image decode into 8-bit BGR with Pillow fallback for AVIF/JXL."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError('file is empty')
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        with Image.open(io.BytesIO(data.tobytes())) as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as err:
        raise ValueError('unreadable or corrupt image data') from err


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def output_name(job_dir, stem: str, ext: str, src_hash: str):
    """<stem>_restored<ext>; content-hash suffix on collisions."""
    job_dir = Path(job_dir)
    base = job_dir / 'restored' / f'{stem}_restored{ext}'
    if base.exists():
        base = job_dir / 'restored' / f'{stem}_restored_{src_hash[:8]}{ext}'
    return base


def encode_image(
    img_bgr,
    ext: str,
    exif_bytes: bytes | None = None,
    *,
    bit_depth: int = 8,
    metadata: archival.MetadataPacket | None = None,
    provenance: dict | None = None,
    preserve_xmp: bool = False,
    fallback_on_missing_codec: bool = False,
) -> bytes:
    """Encode an image with optional lossless EXIF/XMP/IPTC and 16-bit depth."""
    pkt = metadata
    if pkt is None:
        pkt = archival.MetadataPacket(exif=exif_bytes)
    elif exif_bytes and not pkt.exif:
        pkt = archival.MetadataPacket(
            exif=exif_bytes,
            xmp=pkt.xmp,
            iptc=pkt.iptc,
            icc_profile=pkt.icc_profile,
        )
    should_embed_xmp = bool(preserve_xmp or pkt.xmp or provenance)
    encoded = archival.encode_archival_image(
        img_bgr,
        ext,
        bit_depth=bit_depth,
        metadata=pkt,
        provenance=provenance,
        preserve_xmp=should_embed_xmp,
        fallback_on_missing_codec=fallback_on_missing_codec,
    )
    return encoded.data


def _build_provenance(info: dict, output_ext: str, bit_depth: int) -> dict:
    """Build XMP provenance dictionary from completed per-photo metadata."""
    meta = info['meta']
    models_meta = meta.get('models', {})
    id_qa = meta.get('identity_qa')
    min_cosine = None
    if id_qa and id_qa.get('faces'):
        min_cosine = round(
            min(face['cosine_similarity'] for face in id_qa['faces']),
            4,
        )
    return {
        'version': __version__,
        'source_hash': info['src_hash'],
        'preset': meta['preset'],
        'w': meta['w'],
        'w_final': meta['w_final'],
        'output_format': output_ext.lstrip('.').lower(),
        'bit_depth': bit_depth,
        'colorize_model': models_meta.get('colorize'),
        'face_restore_model': models_meta.get('face_restore'),
        'bg_upscale_model': models_meta.get('bg_upscale'),
        'identity_qa_status': id_qa.get('status') if id_qa else None,
        'identity_min_cosine': min_cosine,
    }


def run_pipeline(
    paths,
    preset,
    colorize,
    upscale_bg,
    sink,
    work_state=None,
    cancel=None,
    pause=None,
    *,
    auto_tune_w: bool = False,
    identity_threshold: float = qa.DEFAULT_IDENTITY_THRESHOLD,
    w_min: float | None = None,
    w_max: float = qa.DEFAULT_W_MAX,
    tune_max_steps: int = qa.DEFAULT_TUNE_STEPS,
    tune_strategy: str = 'binary',
    identity_evaluator=None,
    output_format: str = 'auto',
    bit_depth: int = 8,
    preserve_xmp: bool = True,
    fallback_on_missing_codec: bool = False,
    sidecar_sink=None,
):
    """Restore the given paths stage by stage. Returns one public info dict
    per path: {name, status: done|skipped|cancelled|paused, meta?, reason?}.

    sink(name, stem, ext, src_hash, meta, data) is called for every finished
    photo, as soon as it is finished. When a container cannot embed XMP
    natively and sidecar_sink is provided, sidecar_sink(name, stem, ext,
    src_hash, xmp_bytes) receives the merged XMP sidecar bytes.
    """
    if bit_depth not in (8, 16):
        raise ValueError(f'bit_depth must be 8 or 16, got {bit_depth}')
    archival.resolve_output_ext('.jpg', output_format)

    def cancelled():
        return bool(cancel and cancel.get('flag'))

    def paused():
        return bool(pause and pause.get('flag'))

    def stopped():
        return paused() or cancelled()

    def report(stage, done, total, current=None):
        if work_state is not None:
            work_state['stage'] = stage
            work_state['stage_done'] = done
            work_state['stage_total'] = total
            if current is not None:
                work_state['current'] = current

    presets = dict(PRESETS[preset])
    w = presets['w']
    render_factor = presets['render_factor']

    tune_enabled = bool(auto_tune_w or identity_evaluator is not None)
    tune_config = None
    if tune_enabled:
        eff_w_min = float(w) if w_min is None else float(w_min)
        eff_w_max = float(w_max)
        if not (0.0 <= eff_w_min <= eff_w_max <= 1.0):
            raise ValueError(
                f'expected 0.0 <= w_min <= w_max <= 1.0, got [{eff_w_min}, {eff_w_max}]'
            )
        evaluator = (
            identity_evaluator
            if identity_evaluator is not None
            else models.get_arcface_evaluator()
        )
        tune_config = {
            'evaluator': evaluator,
            'threshold': float(identity_threshold),
            'w_min': eff_w_min,
            'w_max': eff_w_max,
            'max_steps': int(tune_max_steps),
            'strategy': tune_strategy,
        }

    # stage 0: read + measure inputs (drop pixel buffers immediately so RAM
    # stays flat regardless of folder size)
    infos = []
    for i, path in enumerate(paths):
        report('reading', i, len(paths))
        metadata = archival.extract_metadata(path)
        info = {
            'name': path.name,
            'stem': path.stem,
            'ext': archival.resolve_output_ext(path.suffix.lower(), output_format),
            'src_hash': sha256_of(path),
            'errors': [],
            'status': 'pending',
            'exif': metadata.exif,
            '_metadata': metadata,
            '_path': path,
        }
        try:
            img_in = read_image_bgr(path)
        except Exception as err:
            info['status'] = 'skipped'
            info['reason'] = f'unreadable: {err}'
            infos.append(info)
            continue
        h, w_px = img_in.shape[:2]
        info['w_in'], info['h_in'] = int(w_px), int(h)
        chroma_in = qa.chroma_variance(cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB))
        info['chroma_in'] = chroma_in
        info['was_gray'] = chroma_in <= 10.0
        info['colorize_needed'] = bool(colorize and info['was_gray'])
        info['sharpness_in'] = qa.sharpness(img_in)
        del img_in
        infos.append(info)
    report('reading', len(paths), len(paths))
    big = [n for n in infos if n['status'] == 'pending'
           and n['w_in'] * n['h_in'] > 24_000_000]
    if big and work_state is not None:
        names = ', '.join(n['name'] for n in big[:3])
        work_state.setdefault('warnings', []).append(
            f'{len(big)} photo(s) above 24 megapixels ({names}) will take '
            'noticeably longer, especially with background upscaling.')

    with tempfile.TemporaryDirectory(prefix='shoebox_stage_') as tmpdir:
        tmp_root = Path(tmpdir)

        # stage 1: colorization (DeOldify artistic)
        to_color = [n for n in infos if n['status'] == 'pending' and n['colorize_needed']]
        if to_color:
            colorizer = models.get_colorizer()
            try:
                for i, info in enumerate(to_color):
                    if stopped():
                        break
                    report('colorizing', i, len(to_color), info['name'])
                    try:
                        img_bgr = read_image_bgr(info['_path'])
                        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                        colored = colorizer.colorize(rgb, render_factor=render_factor)
                        stage1_bgr = cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)
                        stage1_path = tmp_root / f'{i}.png'
                        ok, buf = cv2.imencode('.png', stage1_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if not ok:
                            raise ValueError('failed to buffer colorized intermediate')
                        stage1_path.write_bytes(buf.tobytes())
                        info['_stage1'] = stage1_path
                    except Exception as err:
                        log.exception('colorization failed for %s', info['name'])
                        info['status'] = 'skipped'
                        info['reason'] = f'colorization failed: {err}'
                    finally:
                        img_bgr = rgb = colored = stage1_bgr = buf = None
            finally:
                models.unload('colorizer')
        _sweep_stopped(infos, paused, cancelled)
        report('colorizing', len(to_color), len(to_color))

        # stage 2: face restoration (+ optional ArcFace w tuning + optional
        # RealESRGAN background), QA face count, metrics, archival encode
        to_face = [n for n in infos if n['status'] == 'pending']
        if to_face:
            helper, net = models.get_codeformer()
            bg = models.get_bg_upsampler() if upscale_bg else None
            device = models.get_device()
            try:
                for i, info in enumerate(to_face):
                    if paused():
                        info['status'] = 'paused'
                        continue
                    if cancelled():
                        info['status'] = 'cancelled'
                        continue
                    report('restoring faces', i, len(to_face), info['name'])
                    try:
                        info['_img'] = read_image_bgr(info.get('_stage1') or info['_path'])
                        _restore_one(
                            info, helper, net, bg, device, w, upscale_bg,
                            tune_config=tune_config,
                        )
                        _finish_one(info, preset, w, render_factor, colorize, upscale_bg)
                        provenance = (
                            _build_provenance(info, info['ext'], bit_depth)
                            if preserve_xmp
                            else None
                        )
                        encoded = archival.encode_archival_image(
                            info.pop('_final'),
                            info['ext'],
                            bit_depth=bit_depth,
                            metadata=info.get('_metadata'),
                            provenance=provenance,
                            preserve_xmp=preserve_xmp,
                            fallback_on_missing_codec=fallback_on_missing_codec,
                        )
                        info['ext'] = encoded.ext
                        info['meta']['archival'] = {
                            'format': encoded.format_name,
                            'ext': encoded.ext,
                            'bit_depth': encoded.bit_depth,
                            'codec': encoded.codec,
                            'exif_embedded': encoded.exif_embedded,
                            'xmp_embedded': encoded.xmp_embedded,
                            'iptc_embedded': encoded.iptc_embedded,
                            'xmp_sidecar': bool(encoded.xmp_bytes and not encoded.xmp_embedded),
                            'warnings': encoded.warnings,
                        }
                        if encoded.warnings and work_state is not None:
                            work_state.setdefault('warnings', []).extend(encoded.warnings)
                        sink(info['name'], info['stem'], encoded.ext,
                             info['src_hash'], info['meta'], encoded.data)
                        if sidecar_sink is not None and encoded.xmp_bytes and not encoded.xmp_embedded:
                            sidecar_sink(
                                info['name'],
                                info['stem'],
                                encoded.ext,
                                info['src_hash'],
                                encoded.xmp_bytes,
                            )
                        info['status'] = 'done'
                    except Exception as err:
                        log.exception('processing failed for %s', info['name'])
                        info['status'] = 'skipped'
                        info['reason'] = f'processing failed: {err}'
                    finally:
                        info.pop('_img', None)
                        info.pop('_det', None)
                        info.pop('_metadata', None)
                        stage1 = info.pop('_stage1', None)
                        if stage1 is not None:
                            stage1.unlink(missing_ok=True)
            finally:
                models.unload('face', 'bg', 'arcface')
    report('restoring faces', len(to_face), len(to_face))
    _sweep_stopped(infos, paused, cancelled)
    return _public(infos)


def _sweep_stopped(infos, paused, cancelled):
    """Mark everything still pending according to whichever stop flag tripped
    (pause wins, so a pause during a cancel-request can be resumed)."""
    if paused():
        for info in infos:
            if info['status'] == 'pending':
                info['status'] = 'paused'
    elif cancelled():
        for info in infos:
            if info['status'] == 'pending':
                info['status'] = 'cancelled'


def _project_face_landmarks_5(helper, idx: int) -> np.ndarray | None:
    """Project detected 5-point landmarks into cropped_faces[idx] coordinates.

    Returns None when landmarks or the affine warp matrix are absent or invalid
    so ArcFace alignment falls back cleanly to FFHQ_TEMPLATE_512.
    """
    all_lm = getattr(helper, 'all_landmarks_5', None)
    matrices = getattr(helper, 'affine_matrices', None)
    if not all_lm or not matrices or idx >= len(all_lm) or idx >= len(matrices):
        return None
    lm = all_lm[idx]
    mat = matrices[idx]
    if lm is None or mat is None:
        return None
    lm_arr = np.asarray(lm, dtype=np.float64)
    mat_arr = np.asarray(mat, dtype=np.float64)
    if lm_arr.shape != (5, 2) or mat_arr.shape != (2, 3):
        return None
    if not (np.all(np.isfinite(lm_arr)) and np.all(np.isfinite(mat_arr))):
        return None
    ones = np.ones((5, 1), dtype=np.float64)
    projected = (np.hstack([lm_arr, ones]) @ mat_arr.T).astype(np.float32)
    return projected if np.all(np.isfinite(projected)) else None


def _detect_crop_landmarks_5(
    detector,
    face_bgr: np.ndarray,
    fallback: np.ndarray | None,
) -> np.ndarray | None:
    """Detect 5-point landmarks on a restored face crop, falling back cleanly."""
    if detector is None or not hasattr(detector, 'detect_faces'):
        return fallback
    try:
        import torch

        with torch.no_grad():
            bboxes = detector.detect_faces(face_bgr)
        if bboxes is None or len(bboxes) == 0:
            return fallback
        valid = [
            b for b in bboxes
            if len(b) >= 15 and float(np.linalg.norm([b[6] - b[8], b[7] - b[9]])) >= 5
        ]
        if not valid:
            return fallback
        h, w = face_bgr.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        best = min(
            valid,
            key=lambda b: ((b[0] + b[2]) * 0.5 - cx) ** 2 + ((b[1] + b[3]) * 0.5 - cy) ** 2,
        )
        lm = np.array([[best[i], best[i + 1]] for i in range(5, 15, 2)], dtype=np.float32)
        if lm.shape == (5, 2) and np.all(np.isfinite(lm)):
            return lm
    except Exception as err:
        log.debug('output crop landmark detection failed; reusing input landmarks: %s', err)
    return fallback


def _infer_codeformer_face(net, cropped_face_t, w_val: float, device):
    """Run a single CodeFormer forward pass on one normalized face tensor."""
    import torch
    from basicsr.utils import tensor2img

    with torch.no_grad():
        output = net(cropped_face_t, w=w_val, adain=True)[0]
        restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
    del output
    if getattr(device, 'type', str(device)) == 'cuda':
        torch.cuda.empty_cache()
    return restored_face.astype('uint8')


def _restore_one(info, helper, net, bg, device, w, upscale_bg, tune_config=None):
    """Face restoration for one image, mirroring inference_codeformer.py's
    per-image body, with optional per-face ArcFace fidelity w auto-tuning.
    Inference failures flag instead of passing the original face through."""
    import torch
    from facelib.utils.misc import img2tensor
    from torchvision.transforms.functional import normalize

    info['face_count_in'] = 0
    info['errors'] = []
    info['w_final'] = w
    info['identity_drift'] = False
    info['_det'] = helper.face_detector
    helper.clean_all()
    helper.set_upscale_factor(2 if upscale_bg else 1)
    try:
        helper.read_image(info['_img'])
        num_det = helper.get_face_landmarks_5(
            only_center_face=False, resize=640, eye_dist_threshold=5)
        info['face_count_in'] = int(max(num_det, 0))
        helper.align_warp_face()
    except Exception as err:
        log.warning('face detection failed for %s: %s', info['name'], err)
        info['errors'].append(f'face detection failed: {err}')
        info['face_count_in'] = 0

    evaluator = tune_config.get('evaluator') if tune_config else None
    face_reports: list[dict] = []

    for idx, cropped_face in enumerate(helper.cropped_faces):
        cropped_face_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True)
        normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        cropped_face_t = cropped_face_t.unsqueeze(0).to(device)
        try:
            if tune_config is not None and evaluator is not None:
                lm_in = _project_face_landmarks_5(helper, idx)
                lm_out_fn = (
                    (lambda cand, det=helper.face_detector, fb=lm_in:
                        _detect_crop_landmarks_5(det, cand, fb))
                    if lm_in is not None and getattr(helper, 'face_detector', None) is not None
                    else None
                )
                tuned = qa.tune_face_fidelity(
                    cropped_face,
                    lambda w_try, t=cropped_face_t: _infer_codeformer_face(net, t, w_try, device),
                    evaluator,
                    w_min=tune_config['w_min'],
                    w_max=tune_config['w_max'],
                    threshold=tune_config['threshold'],
                    max_steps=tune_config['max_steps'],
                    strategy=tune_config['strategy'],
                    landmarks_in=lm_in,
                    landmarks_out_fn=lm_out_fn,
                )
                restored_face = tuned.pop('restored_face')
                tuned['face_index'] = idx
                face_reports.append(tuned)
            else:
                restored_face = _infer_codeformer_face(net, cropped_face_t, w, device)
            helper.add_restored_face(restored_face.astype('uint8'), cropped_face)
        except Exception as err:
            # deliberate difference from upstream: record and flag, never
            # paste the original face back pretending it was restored
            log.warning('CodeFormer inference failed for %s face %d: %s',
                        info['name'], idx, err)
            info['errors'].append(f'face {idx} restoration failed: {err}')
            if getattr(device, 'type', str(device)) == 'cuda':
                torch.cuda.empty_cache()

    if tune_config is not None:
        if evaluator is None:
            info['identity_qa'] = {
                'enabled': True,
                'status': 'unavailable',
                'reason': 'ArcFace weights w600k_r50.onnx not found in local cache',
                'threshold': tune_config['threshold'],
                'w_min': tune_config['w_min'],
                'w_max': tune_config['w_max'],
                'max_steps': tune_config['max_steps'],
                'strategy': tune_config['strategy'],
                'backend': None,
                'faces': [],
            }
        elif not face_reports:
            info['identity_qa'] = {
                'enabled': True,
                'status': 'no_faces',
                'threshold': tune_config['threshold'],
                'w_min': tune_config['w_min'],
                'w_max': tune_config['w_max'],
                'max_steps': tune_config['max_steps'],
                'strategy': tune_config['strategy'],
                'backend': getattr(evaluator, 'backend_name', 'custom'),
                'faces': [],
            }
        else:
            chosen_ws = [face['w_chosen'] for face in face_reports]
            info['w_final'] = round(max(chosen_ws), 4)
            any_fallback = any(not face['passed'] for face in face_reports)
            any_tuned = any(face['status'] == 'tuned' for face in face_reports)
            overall_status = 'fallback' if any_fallback else ('tuned' if any_tuned else 'pass')
            info['identity_drift'] = any_fallback
            info['identity_qa'] = {
                'enabled': True,
                'status': overall_status,
                'threshold': tune_config['threshold'],
                'w_min': tune_config['w_min'],
                'w_max': tune_config['w_max'],
                'max_steps': tune_config['max_steps'],
                'strategy': tune_config['strategy'],
                'backend': getattr(evaluator, 'backend_name', 'custom'),
                'faces': face_reports,
            }

    if not helper.cropped_faces:
        # no detectable faces: still apply background upscaling when requested
        if bg is not None:
            try:
                info['_final'] = bg.enhance(info['_img'], outscale=2)[0]
            except Exception as err:
                log.warning('background upscale failed for %s: %s', info['name'], err)
                info['errors'].append(f'background upscale failed: {err}')
                info['_final'] = info['_img']
        else:
            info['_final'] = info['_img']
        return

    try:
        bg_img = bg.enhance(info['_img'], outscale=2)[0] if bg is not None else None
        helper.get_inverse_affine(None)
        paste_kwargs = {}
        if bg is not None:
            paste_kwargs = {'upsample_img': bg_img, 'face_upsampler': bg}
        info['_final'] = helper.paste_faces_to_input_image(**paste_kwargs)
    except Exception as err:
        log.warning('paste-back failed for %s: %s', info['name'], err)
        info['errors'].append(f'paste-back failed: {err}')
        info['_final'] = info['_img']


def _finish_one(info, preset, w, render_factor, colorize, upscale_bg):
    """QA face count (the helper's own detector), metrics, flags, metadata."""
    final = info['_final']
    if final.shape[:2] != (info['h_in'], info['w_in']):
        resized = cv2.resize(final, (info['w_in'], info['h_in']),
                             interpolation=cv2.INTER_AREA)
    else:
        resized = final
    info['sharpness_out'] = qa.sharpness(resized)
    info['face_count_out'] = _count_faces(final, info['_det'])
    info['chroma_out'] = qa.chroma_variance(
        cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    info['flags'] = qa.evaluate(
        face_errors=info['errors'],
        face_count_in=info['face_count_in'],
        face_count_out=info['face_count_out'],
        sharpness_in=info['sharpness_in'],
        sharpness_out=info['sharpness_out'],
        was_gray=info['was_gray'],
        colorize_requested=bool(colorize),
        restored_still_gray=info['chroma_out'] <= 10.0,
        identity_drift=bool(info.get('identity_drift', False)),
    )
    info['meta'] = {
        'source_hash': info['src_hash'],
        'models': {
            'colorize': 'DeOldify ColorizeArtistic_gen.pth' if info['colorize_needed'] else None,
            'face_restore': 'CodeFormer codeformer.pth (retinaface_resnet50 detection)',
            'bg_upscale': 'RealESRGAN_x2plus.pth x2' if upscale_bg else None,
        },
        'preset': preset,
        'w': w,
        'w_final': info.get('w_final', w),
        'render_factor': render_factor,
        'w_in': info['w_in'],
        'h_in': info['h_in'],
        'w_out': int(final.shape[1]),
        'h_out': int(final.shape[0]),
        'face_count_in': info['face_count_in'],
        'face_count_out': info['face_count_out'],
        'sharpness_in': round(info['sharpness_in'], 2),
        'sharpness_out': round(info['sharpness_out'], 2),
        'chroma_in': round(info['chroma_in'], 2),
        'chroma_out': round(info['chroma_out'], 2),
        'errors': info['errors'],
        'flags': info['flags'],
    }
    if 'identity_qa' in info:
        info['meta']['identity_qa'] = info['identity_qa']


def _count_faces(img_bgr, detector):
    """Count detectable faces on a restored image (QA mirror of the
    detector's own preprocessing in FaceRestoreHelper)."""
    import torch

    h, w = img_bgr.shape[:2]
    scale = 640 / min(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=interp)
    with torch.no_grad():
        bboxes = detector.detect_faces(img)
    if bboxes is None or bboxes.shape[0] == 0:
        return 0
    count = 0
    for bbox in bboxes:
        eye_dist = float(np.linalg.norm([bbox[6] - bbox[8], bbox[7] - bbox[9]]))
        if eye_dist >= 5:
            count += 1
    return count


def _public(infos):
    out = []
    for info in infos:
        pub = {'name': info['name'], 'status': info['status'],
               'src_hash': info['src_hash']}
        if info['status'] == 'skipped':
            pub['reason'] = info.get('reason', 'unknown')
        if info['status'] == 'done':
            pub['meta'] = info['meta']
        out.append(pub)
    return out


def next_preset(preset):
    i = PRESET_ORDER.index(preset) if preset in PRESET_ORDER else 0
    return PRESET_ORDER[min(i + 1, len(PRESET_ORDER) - 1)]
