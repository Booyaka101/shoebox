"""CPU-only unit and integration tests for 5-point ArcFace fidelity auto-tuning.

Copyright (c) Christo Bosch (Booyaka101, cbosch101@gmail.com).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
import torch

from app import models, pipeline, qa


def _apply_similarity(pts: np.ndarray, scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad) * scale, math.sin(rad) * scale
    mat = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (pts.astype(np.float64) @ mat.T + np.array([tx, ty], dtype=np.float64)).astype(np.float32)


def test_umeyama_recovers_exact_similarity_transform():
    src = _apply_similarity(qa.ARCFACE_TEMPLATE_112, scale=2.3, angle_deg=18.5, tx=120.0, ty=85.0)
    matrix = qa.estimate_similarity_transform(src)
    assert matrix.shape == (2, 3)

    ones = np.ones((5, 1), dtype=np.float32)
    mapped = np.hstack([src, ones]) @ matrix.T
    assert np.allclose(mapped, qa.ARCFACE_TEMPLATE_112, atol=1e-3)

    # Pure similarity check: orthogonal columns with equal positive scale
    lin = matrix[:, :2].astype(np.float64)
    col0_norm = np.linalg.norm(lin[:, 0])
    col1_norm = np.linalg.norm(lin[:, 1])
    assert abs(col0_norm - col1_norm) < 1e-4
    assert abs(np.dot(lin[:, 0], lin[:, 1])) < 1e-4
    assert np.linalg.det(lin) > 0


def test_align_face_5pt_warps_landmarks_and_validates_input():
    canvas = np.zeros((320, 320, 3), dtype=np.uint8)
    src = _apply_similarity(qa.ARCFACE_TEMPLATE_112, scale=1.8, angle_deg=-12.0, tx=60.0, ty=55.0)
    for x, y in src:
        cv2.circle(canvas, (round(float(x)), round(float(y))), 4, (255, 255, 255), -1)

    aligned = qa.align_face_5pt(canvas, src, output_size=112)
    assert aligned.shape == (112, 112, 3)
    assert aligned.dtype == np.uint8

    # Every warped landmark marker should land brightly on the canonical template point
    for tx, ty in qa.ARCFACE_TEMPLATE_112:
        rx, ry = round(float(tx)), round(float(ty))
        patch = aligned[ry - 2:ry + 3, rx - 2:rx + 3]
        assert int(patch.max()) > 180

    with pytest.raises(ValueError, match='expected 5-point landmarks'):
        qa.align_face_5pt(canvas, src[:4])

    with pytest.raises(ValueError, match='zero spatial variance'):
        qa.estimate_similarity_transform(np.ones((5, 2), dtype=np.float32) * 50.0)


def test_ffhq_crop_alignment_and_arcface_preprocessing():
    crop_512 = np.full((512, 512, 3), (20, 120, 220), dtype=np.uint8)
    aligned = qa.align_ffhq_crop_to_arcface(crop_512, output_size=112)
    assert aligned.shape == (112, 112, 3)

    blob = qa.preprocess_arcface_input(aligned)
    assert blob.shape == (1, 3, 112, 112)
    assert blob.dtype == np.float32
    assert -1.0 <= float(blob.min()) <= float(blob.max()) <= 1.0
    # BGR (20, 120, 220) -> RGB (220, 120, 20), so R channel > G > B at center
    assert float(blob[0, 0, 56, 56]) > float(blob[0, 1, 56, 56]) > float(blob[0, 2, 56, 56])


def test_cosine_similarity_edge_cases():
    a = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 0.0, 5.0], dtype=np.float32)
    assert qa.cosine_similarity(a, a * 2.0) == pytest.approx(1.0, abs=1e-6)
    assert qa.cosine_similarity(a, -a) == pytest.approx(-1.0, abs=1e-6)
    assert qa.cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)
    assert qa.cosine_similarity(a, np.zeros(3, dtype=np.float32)) == 0.0


def test_find_arcface_model_path_local_cache_order(tmp_path, monkeypatch):
    monkeypatch.delenv('SHOEBOX_ARCFACE_MODEL', raising=False)
    monkeypatch.setenv('SHOEBOX_WEIGHTS', str(tmp_path / 'weights'))
    monkeypatch.setenv('INSIGHTFACE_HOME', str(tmp_path / 'insightface'))

    # Missing everywhere returns None without downloading
    assert qa.find_arcface_model_path() is None

    # Zero-byte file is ignored
    zero_file = tmp_path / 'weights' / 'arcface' / 'w600k_r50.onnx'
    zero_file.parent.mkdir(parents=True)
    zero_file.write_bytes(b'')
    assert qa.find_arcface_model_path() is None

    # InsightFace cache auto-detected
    buffalo = tmp_path / 'insightface' / 'models' / 'buffalo_l' / 'w600k_r50.onnx'
    buffalo.parent.mkdir(parents=True)
    buffalo.write_bytes(b'fake-onnx')
    assert qa.find_arcface_model_path() == buffalo

    # Weights dir takes precedence over InsightFace cache
    zero_file.write_bytes(b'weights-onnx')
    assert qa.find_arcface_model_path() == zero_file

    # Env var takes precedence over weights dir
    env_file = tmp_path / 'custom_w600k.onnx'
    env_file.write_bytes(b'env-onnx')
    monkeypatch.setenv('SHOEBOX_ARCFACE_MODEL', str(env_file))
    assert qa.find_arcface_model_path() == env_file

    # Explicit path wins over all
    explicit = tmp_path / 'explicit.onnx'
    explicit.write_bytes(b'explicit-onnx')
    assert qa.find_arcface_model_path(explicit) == explicit


def _deterministic_embedder(aligned_bgr: np.ndarray) -> np.ndarray:
    """Deterministic CPU embedder mapping aligned 112x112 face stats to 8-d vector."""
    assert aligned_bgr.shape == (112, 112, 3)
    rgb = aligned_bgr.astype(np.float32) / 255.0
    means = rgb.mean(axis=(0, 1))
    stds = rgb.std(axis=(0, 1))
    top_mean = float(rgb[:56].mean())
    bot_mean = float(rgb[56:].mean())
    return np.array(
        [means[0], means[1], means[2], stds[0], stds[1], stds[2], top_mean, bot_mean],
        dtype=np.float32,
    )


def test_arcface_evaluator_with_injectable_embedder():
    evaluator = qa.ArcFaceIdentityEvaluator(embedder=_deterministic_embedder, name='det-cpu')
    face_a = np.full((512, 512, 3), (40, 100, 180), dtype=np.uint8)
    face_b = np.full((512, 512, 3), (200, 30, 20), dtype=np.uint8)

    sim_same = evaluator.similarity(face_a, face_a.copy())
    sim_diff = evaluator.similarity(face_a, face_b)
    assert sim_same == pytest.approx(1.0, abs=1e-5)
    assert sim_diff < sim_same - 0.3


def test_tune_face_fidelity_immediate_pass_single_step():
    orig = np.full((112, 112, 3), 120, dtype=np.uint8)
    calls: list[float] = []

    def restore_fn(w_val: float) -> np.ndarray:
        calls.append(w_val)
        return orig.copy()

    result = qa.tune_face_fidelity(
        orig,
        restore_fn,
        lambda _a, _b: 0.91,
        w_min=0.2,
        w_max=0.95,
        threshold=0.65,
        max_steps=5,
    )
    assert result['status'] == 'pass'
    assert result['passed'] is True
    assert result['w_chosen'] == 0.2
    assert len(calls) == 1
    assert len(result['steps']) == 1


def _luma_restore_fn(w_val: float) -> np.ndarray:
    return np.full((112, 112, 3), round(w_val * 255), dtype=np.uint8)


def test_tune_face_fidelity_binary_search_converges():
    orig = np.full((112, 112, 3), 100, dtype=np.uint8)

    def evaluator(_orig: np.ndarray, cand: np.ndarray) -> float:
        w_est = float(cand[0, 0, 0]) / 255.0
        return 0.30 + 0.60 * w_est  # >= 0.672 when w >= 0.62

    result = qa.tune_face_fidelity(
        orig,
        _luma_restore_fn,
        evaluator,
        w_min=0.2,
        w_max=0.95,
        threshold=0.67,
        max_steps=6,
        strategy='binary',
    )
    assert result['status'] == 'tuned'
    assert result['passed'] is True
    assert 0.61 <= result['w_chosen'] <= 0.70
    assert result['cosine_similarity'] >= 0.67
    assert len(result['steps']) <= 6


def test_tune_face_fidelity_grid_search_early_stops():
    orig = np.full((112, 112, 3), 100, dtype=np.uint8)

    result = qa.tune_face_fidelity(
        orig,
        _luma_restore_fn,
        lambda _orig, cand: float(cand[0, 0, 0]) / 255.0,
        w_min=0.2,
        w_max=1.0,
        threshold=0.55,
        max_steps=5,  # grid: 0.2, 0.4, 0.6, 0.8, 1.0
        strategy='grid',
    )
    assert result['status'] == 'tuned'
    assert result['passed'] is True
    assert result['w_chosen'] == pytest.approx(0.6, abs=1e-3)
    assert len(result['steps']) == 3  # stopped as soon as 0.6 passed


def test_tune_face_fidelity_safe_fallback_on_drift():
    orig = np.full((112, 112, 3), 100, dtype=np.uint8)

    result = qa.tune_face_fidelity(
        orig,
        _luma_restore_fn,
        lambda _orig, cand: 0.20 + 0.30 * (float(cand[0, 0, 0]) / 255.0),
        w_min=0.2,
        w_max=0.95,
        threshold=0.70,
        max_steps=5,
    )
    assert result['status'] == 'fallback'
    assert result['passed'] is False
    assert result['w_chosen'] == 0.95
    assert result['cosine_similarity'] < 0.70
    assert len(result['steps']) == 2  # checked w_min and w_max, immediately fell back


class _MockTwoFaceHelper:
    """CPU-only mock FaceRestoreHelper exposing two distinct 512x512 face crops."""

    face_detector = None

    def __init__(self, faces: list[np.ndarray]):
        self._source_faces = faces
        self.cropped_faces: list[np.ndarray] = []
        self.restored_faces: list[np.ndarray] = []
        self._input_img: np.ndarray | None = None

    def clean_all(self):
        self.cropped_faces = []
        self.restored_faces = []

    def set_upscale_factor(self, _factor):
        pass

    def read_image(self, img):
        self._input_img = img.copy()

    def get_face_landmarks_5(self, **_kwargs):
        return len(self._source_faces)

    def align_warp_face(self):
        self.cropped_faces = [f.copy() for f in self._source_faces]

    def add_restored_face(self, restored_face, _input_face=None):
        self.restored_faces.append(restored_face.copy())

    def get_inverse_affine(self, _path):
        pass

    def paste_faces_to_input_image(self, **_kwargs):
        return self._input_img.copy()


class _BlendingCodeFormerNet:
    """Deterministic CPU stand-in for CodeFormer blending input with drifted color by w."""

    def __init__(self, drift_per_face: list[float]):
        self._drift = drift_per_face
        self._call_w: list[float] = []

    def __call__(self, tensor: torch.Tensor, w: float = 0.5, adain: bool = True):
        self._call_w.append(float(w))
        # Use tensor mean on channel 0 to distinguish face 0 vs face 1 deterministically
        red_mean = float(tensor[0, 0].mean())
        drift_strength = self._drift[0] if red_mean < 0.0 else self._drift[1]
        # Higher w stays closer to input tensor; lower w pushes toward opposite sign
        blended = tensor * (1.0 - drift_strength * (1.0 - w)) + (-tensor) * (drift_strength * (1.0 - w))
        return (blended,)


def test_pipeline_per_face_auto_tuning_integration_cpu(tmp_path, monkeypatch):
    # Create a textured color image so colorize skips and sharpness stays valid
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :, 0] = 40
    img[:, :, 1] = 150
    img[:, :, 2] = 220
    cv2.rectangle(img, (20, 20), (100, 100), (200, 60, 30), 2)
    src = tmp_path / 'family.jpg'
    cv2.imwrite(str(src), img)

    # Face 0 has low R (blueish), Face 1 has high R (reddish)
    face0 = np.full((128, 128, 3), (200, 80, 40), dtype=np.uint8)
    face1 = np.full((128, 128, 3), (30, 90, 220), dtype=np.uint8)
    helper = _MockTwoFaceHelper([face0, face1])
    # Face 0 barely drifts (passes immediately at w=0.2), Face 1 drifts strongly until higher w
    net = _BlendingCodeFormerNet(drift_per_face=[0.05, 0.85])
    evaluator = qa.ArcFaceIdentityEvaluator(embedder=_deterministic_embedder, name='det-cpu')

    monkeypatch.setattr(models, 'get_codeformer', lambda: (helper, net))
    monkeypatch.setattr(models, 'get_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(models, 'unload', lambda *a: None)
    monkeypatch.setattr(pipeline, '_count_faces', lambda _img, _det: 2)

    captured = {}
    infos = pipeline.run_pipeline(
        [src],
        'low',
        colorize=False,
        upscale_bg=False,
        sink=lambda name, stem, ext, h, meta, data: captured.update(meta=meta, data=data),
        auto_tune_w=True,
        identity_threshold=0.92,
        w_min=0.2,
        w_max=0.95,
        tune_max_steps=6,
        identity_evaluator=evaluator,
    )
    assert infos[0]['status'] == 'done'
    meta = captured['meta']
    id_qa = meta['identity_qa']
    assert id_qa['enabled'] is True
    assert id_qa['status'] == 'tuned'
    assert id_qa['backend'] == 'det-cpu'
    assert len(id_qa['faces']) == 2
    assert id_qa['faces'][0]['status'] == 'pass'
    assert id_qa['faces'][0]['w_chosen'] == 0.2
    assert id_qa['faces'][1]['status'] == 'tuned'
    assert id_qa['faces'][1]['w_chosen'] > 0.2
    assert meta['w_final'] == id_qa['faces'][1]['w_chosen']
    assert qa.IDENTITY_DRIFT not in meta['flags']


def _run_single_face_pipeline(tmp_path, monkeypatch, filename: str, preset: str, **run_kwargs):
    img = np.full((64, 64, 3), (40, 150, 220), dtype=np.uint8)
    src = tmp_path / filename
    cv2.imwrite(str(src), img)

    face0 = np.full((128, 128, 3), (200, 80, 40), dtype=np.uint8)
    helper = _MockTwoFaceHelper([face0])
    net = _BlendingCodeFormerNet(drift_per_face=[0.5, 0.5])

    monkeypatch.setattr(models, 'get_codeformer', lambda: (helper, net))
    monkeypatch.setattr(models, 'get_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(models, 'unload', lambda *a: None)
    monkeypatch.setattr(pipeline, '_count_faces', lambda _img, _det: 1)

    return pipeline.run_pipeline(
        [src],
        preset,
        colorize=False,
        upscale_bg=False,
        sink=lambda *args: None,
        auto_tune_w=True,
        **run_kwargs,
    )[0]['meta']


def test_pipeline_identity_drift_flags_photo_cpu(tmp_path, monkeypatch):
    meta = _run_single_face_pipeline(
        tmp_path,
        monkeypatch,
        'portrait.jpg',
        'low',
        identity_threshold=0.80,
        w_min=0.2,
        w_max=0.95,
        identity_evaluator=lambda _orig, _rest: 0.42,
    )
    assert meta['identity_qa']['status'] == 'fallback'
    assert meta['w_final'] == 0.95
    assert qa.IDENTITY_DRIFT in meta['flags']


def test_pipeline_unavailable_arcface_weights_falls_back_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(models, 'get_arcface_evaluator', lambda: None)
    meta = _run_single_face_pipeline(tmp_path, monkeypatch, 'scan.jpg', 'balanced')
    assert meta['w_final'] == 0.5
    assert meta['identity_qa']['status'] == 'unavailable'
    assert qa.IDENTITY_DRIFT not in meta['flags']


def test_pipeline_passes_projected_5pt_landmarks_to_tune_face_fidelity(tmp_path, monkeypatch):
    img = np.full((128, 128, 3), (40, 150, 220), dtype=np.uint8)
    src = tmp_path / 'landmarks.jpg'
    cv2.imwrite(str(src), img)

    raw_lm = np.array(
        [[20.0, 30.0], [60.0, 30.0], [40.0, 50.0], [25.0, 70.0], [55.0, 70.0]],
        dtype=np.float32,
    )
    affine = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 15.0]], dtype=np.float32)
    expected_in = np.array(
        [[50.0, 75.0], [130.0, 75.0], [90.0, 115.0], [60.0, 155.0], [120.0, 155.0]],
        dtype=np.float32,
    )
    det_out_lm = expected_in + 3.0

    class _SpyDetector:
        def detect_faces(self, _crop):
            row = [0.0, 0.0, 200.0, 200.0, 0.99]
            for x, y in det_out_lm:
                row.extend([float(x), float(y)])
            return np.array([row], dtype=np.float32)

    helper = _MockTwoFaceHelper([np.full((256, 256, 3), 120, dtype=np.uint8)])
    helper.all_landmarks_5 = [raw_lm]
    helper.affine_matrices = [affine]
    helper.face_detector = _SpyDetector()
    net = _BlendingCodeFormerNet(drift_per_face=[0.1, 0.1])

    captured = {}

    class _SpyEvaluator:
        backend_name = 'spy'

        def similarity(self, _orig, _rest, landmarks_in=None, landmarks_out=None):
            captured['landmarks_in'] = landmarks_in
            captured['landmarks_out'] = landmarks_out
            return 0.95

    monkeypatch.setattr(models, 'get_codeformer', lambda: (helper, net))
    monkeypatch.setattr(models, 'get_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(models, 'unload', lambda *a: None)
    monkeypatch.setattr(pipeline, '_count_faces', lambda _img, _det: 1)

    pipeline.run_pipeline(
        [src],
        'low',
        colorize=False,
        upscale_bg=False,
        sink=lambda *args: None,
        auto_tune_w=True,
        identity_evaluator=_SpyEvaluator(),
    )
    assert np.allclose(captured['landmarks_in'], expected_in, atol=1e-4)
    assert np.allclose(captured['landmarks_out'], det_out_lm, atol=1e-4)

    # Without helper.all_landmarks_5, falls back cleanly to None (FFHQ_TEMPLATE_512)
    helper_no_lm = _MockTwoFaceHelper([np.full((256, 256, 3), 120, dtype=np.uint8)])
    monkeypatch.setattr(models, 'get_codeformer', lambda: (helper_no_lm, net))
    captured.clear()
    pipeline.run_pipeline(
        [src],
        'low',
        colorize=False,
        upscale_bg=False,
        sink=lambda *args: None,
        auto_tune_w=True,
        identity_evaluator=_SpyEvaluator(),
    )
    assert captured['landmarks_in'] is None
    assert captured['landmarks_out'] is None


def test_project_face_landmarks_5_rejects_invalid_shapes():
    class _BadHelper:
        all_landmarks_5 = [np.zeros((3, 2), dtype=np.float32)]
        affine_matrices = [np.eye(2, 3, dtype=np.float32)]

    assert pipeline._project_face_landmarks_5(_BadHelper(), 0) is None
    assert pipeline._project_face_landmarks_5(_BadHelper(), 1) is None

    _BadHelper.all_landmarks_5 = [np.full((5, 2), np.nan, dtype=np.float32)]
    assert pipeline._project_face_landmarks_5(_BadHelper(), 0) is None


def test_pipeline_rejects_effective_w_min_above_w_max(tmp_path, monkeypatch):
    src = tmp_path / 'a.jpg'
    cv2.imwrite(str(src), np.full((16, 16, 3), 100, dtype=np.uint8))
    monkeypatch.setattr(models, 'get_arcface_evaluator', lambda: None)
    with pytest.raises(ValueError, match='w_min <= w_max'):
        pipeline.run_pipeline(
            [src],
            'max',
            colorize=False,
            upscale_bg=False,
            sink=lambda *args: None,
            auto_tune_w=True,
            w_min=None,
            w_max=0.8,
        )
