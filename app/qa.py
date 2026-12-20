"""QA rules and ArcFace closed-loop identity fidelity tuning for shoebox.

Copyright (c) Christo Bosch (Booyaka101, cbosch101@gmail.com).

A photo lands in the review queue when something about the restoration is
suspect:

  * any inference exception during face restoration
  * fewer faces detected in the restored output than in the input
  * sharpness (Laplacian variance) dropped more than 15%
  * a grayscale photo that was asked to be colorized but came back gray
  * face identity cosine similarity stayed below threshold after tuning

Each rule returns a stable reason string; the gallery shows them verbatim.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

SHARPNESS_DROP = 0.15

FACE_FAILED = 'face restoration failed - review'
FACE_LOST = 'fewer faces detected after restoration'
SHARPNESS_LOST = 'sharpness dropped more than 15%'
STAYED_GRAY = 'colorization ran but the photo is still grayscale'
IDENTITY_DRIFT = 'face identity similarity below threshold - review'

DEFAULT_IDENTITY_THRESHOLD = 0.65
DEFAULT_W_MIN = 0.2
DEFAULT_W_MAX = 0.95
DEFAULT_TUNE_STEPS = 5

# Standard InsightFace / ArcFace 112x112 5-point reference landmarks:
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Standard CodeFormer / FaceRestoreHelper FFHQ 512x512 5-point template.
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def sharpness(gray_bgr_image):
    """Variance of the Laplacian on the grayscale image (classic focus metric)."""
    if gray_bgr_image.ndim == 3:
        gray = cv2.cvtColor(gray_bgr_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_bgr_image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def chroma_variance(rgb_or_bgr_image):
    """Mean of per-pixel channel spread: ~0 for grayscale, >0 for color."""
    img = rgb_or_bgr_image.astype(np.int16)
    if img.ndim == 2 or img.shape[2] == 1:
        return 0.0
    d1 = (img[:, :, 0] - img[:, :, 1]).var()
    d2 = (img[:, :, 1] - img[:, :, 2]).var()
    d3 = (img[:, :, 2] - img[:, :, 0]).var()
    return float((d1 + d2 + d3) / 3.0)


def evaluate(
    face_errors,
    face_count_in,
    face_count_out,
    sharpness_in,
    sharpness_out,
    was_gray,
    colorize_requested,
    restored_still_gray,
    *,
    identity_drift: bool = False,
):
    """Return the list of flag reasons for one photo (empty when clean)."""
    flags = []
    if face_errors:
        flags.append(FACE_FAILED)
    if face_count_out < face_count_in:
        flags.append(FACE_LOST)
    if sharpness_in > 0 and sharpness_out < sharpness_in * (1 - SHARPNESS_DROP):
        flags.append(SHARPNESS_LOST)
    if was_gray and colorize_requested and restored_still_gray:
        flags.append(STAYED_GRAY)
    if identity_drift:
        flags.append(IDENTITY_DRIFT)
    return flags


# ---------------------------------------------- 5-point Umeyama alignment


def estimate_similarity_transform(
    src_pts: np.ndarray,
    dst_pts: np.ndarray | None = None,
    output_size: int = 112,
) -> np.ndarray:
    """Compute a 2x3 Umeyama similarity matrix mapping src_pts -> dst_pts.

    Estimates uniform scale, rotation, and translation (no shear or reflection)
    minimizing least-squares alignment error.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    if dst_pts is None:
        dst = ARCFACE_TEMPLATE_112.astype(np.float64) * (float(output_size) / 112.0)
    else:
        dst = np.asarray(dst_pts, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError(
            f'expected matching (N>=3, 2) point arrays, got {src.shape} and {dst.shape}'
        )
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError('landmarks contain non-finite coordinates')

    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    var_src = float(np.sum(src_demean ** 2) / n)
    if var_src <= 1e-12:
        raise ValueError('degenerate source landmarks with zero spatial variance')

    cov = (dst_demean.T @ src_demean) / n
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[1] = -1.0

    u, s, vt = np.linalg.svd(cov)
    rank = int(np.linalg.matrix_rank(cov))
    if rank == 0:
        raise ValueError('degenerate landmark covariance matrix')
    if rank == 1:
        if np.linalg.det(u) * np.linalg.det(vt) > 0:
            rot = u @ vt
        else:
            d_fix = np.array([1.0, -1.0], dtype=np.float64)
            rot = u @ np.diag(d_fix) @ vt
    else:
        rot = u @ np.diag(d) @ vt

    scale = float(np.sum(s * d) / var_src)
    trans = dst_mean - scale * (rot @ src_mean)

    matrix = np.empty((2, 3), dtype=np.float32)
    matrix[:, :2] = (scale * rot).astype(np.float32)
    matrix[:, 2] = trans.astype(np.float32)
    return matrix


def align_face_5pt(
    img_bgr: np.ndarray,
    landmarks_5: np.ndarray,
    output_size: int = 112,
    template: np.ndarray | None = None,
) -> np.ndarray:
    """Warp a BGR image to a canonical 5-point aligned ArcFace crop."""
    pts = np.asarray(landmarks_5, dtype=np.float32)
    if pts.shape != (5, 2):
        raise ValueError(f'expected 5-point landmarks with shape (5, 2), got {pts.shape}')
    matrix = estimate_similarity_transform(pts, dst_pts=template, output_size=output_size)
    return cv2.warpAffine(
        img_bgr,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def align_ffhq_crop_to_arcface(face_bgr: np.ndarray, output_size: int = 112) -> np.ndarray:
    """Align a CodeFormer FFHQ face crop (e.g. 512x512) to ArcFace 112x112."""
    h, w = face_bgr.shape[:2]
    scaled_ffhq = FFHQ_TEMPLATE_512.copy()
    scaled_ffhq[:, 0] *= float(w) / 512.0
    scaled_ffhq[:, 1] *= float(h) / 512.0
    return align_face_5pt(face_bgr, scaled_ffhq, output_size=output_size)


def prepare_arcface_crop(
    img_bgr: np.ndarray,
    landmarks_5: np.ndarray | None = None,
    output_size: int = 112,
) -> np.ndarray:
    """Return a 3-channel uint8 BGR crop aligned to the ArcFace template."""
    arr = img_bgr
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if arr.dtype == np.uint16:
            arr = np.round(arr.astype(np.float32) / 257.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    if landmarks_5 is not None:
        return align_face_5pt(arr, landmarks_5, output_size=output_size)
    if arr.shape[:2] == (output_size, output_size):
        return arr
    return align_ffhq_crop_to_arcface(arr, output_size=output_size)


# ------------------------------------------- ArcFace ONNX embedder & scoring


def preprocess_arcface_input(aligned_bgr_112: np.ndarray) -> np.ndarray:
    """Convert an aligned 112x112 BGR face into NCHW float32 ArcFace tensor."""
    if aligned_bgr_112.shape[:2] != (112, 112):
        aligned_bgr_112 = cv2.resize(
            aligned_bgr_112, (112, 112), interpolation=cv2.INTER_LINEAR
        )
    rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized = (rgb - 127.5) / 127.5
    return np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized 1D float32 embedding (zeros if near-zero norm)."""
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm <= 1e-12:
        return np.zeros_like(flat)
    return flat / norm


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Cosine similarity in [-1.0, 1.0] between two embedding vectors."""
    a = l2_normalize(emb_a)
    b = l2_normalize(emb_b)
    if float(np.linalg.norm(a)) <= 1e-12 or float(np.linalg.norm(b)) <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def find_arcface_model_path(explicit_path: Path | str | None = None) -> Path | None:
    """Auto-detect local `w600k_r50.onnx` weights without network downloads."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    env_model = os.environ.get('SHOEBOX_ARCFACE_MODEL', '').strip()
    if env_model:
        candidates.append(Path(env_model))

    weights_env = os.environ.get('SHOEBOX_WEIGHTS', '').strip()
    weights_root = Path(weights_env) if weights_env else Path(__file__).resolve().parents[1] / 'weights'
    candidates.extend([
        weights_root / 'arcface' / 'w600k_r50.onnx',
        weights_root / 'w600k_r50.onnx',
    ])

    insightface_env = os.environ.get('INSIGHTFACE_HOME', '').strip()
    insightface_root = Path(insightface_env) if insightface_env else Path.home() / '.insightface'
    candidates.extend([
        insightface_root / 'models' / 'buffalo_l' / 'w600k_r50.onnx',
        insightface_root / 'models' / 'w600k_r50.onnx',
    ])

    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        except OSError:
            continue
    return None


class ArcFaceOnnxEmbedder:
    """CPU-only ArcFace `w600k_r50.onnx` embedder (onnxruntime or OpenCV DNN)."""

    def __init__(self, model_path: Path | str):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f'ArcFace model not found: {self.model_path}')
        self._ort_session = None
        self._ort_input_name = None
        self._cv_net = None
        self.backend_name = 'opencv-dnn-cpu'
        self._load_backend()

    def _load_backend(self) -> None:
        try:
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(self.model_path),
                providers=['CPUExecutionProvider'],
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self.backend_name = 'onnxruntime-cpu'
            return
        except ImportError:
            pass
        except (RuntimeError, ValueError, OSError) as err:
            log.warning('onnxruntime failed to load %s (%s); trying OpenCV DNN', self.model_path, err)

        self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self._cv_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.backend_name = 'opencv-dnn-cpu'

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized embedding from an aligned 112x112 BGR crop."""
        blob = preprocess_arcface_input(aligned_bgr_112)
        if self._ort_session is not None:
            out = self._ort_session.run(None, {self._ort_input_name: blob})[0]
        else:
            self._cv_net.setInput(blob)
            out = self._cv_net.forward()
        return l2_normalize(out)


class ArcFaceIdentityEvaluator:
    """5-point aligned ArcFace cosine identity evaluator with injectable embedder."""

    def __init__(
        self,
        embedder=None,
        model_path: Path | str | None = None,
        output_size: int = 112,
        name: str | None = None,
    ):
        self.output_size = int(output_size)
        if embedder is not None:
            self._embedder = embedder
            self.backend_name = name or getattr(embedder, 'backend_name', 'custom-embedder')
        else:
            resolved = find_arcface_model_path(model_path)
            if resolved is None:
                raise FileNotFoundError(
                    'ArcFace weights w600k_r50.onnx not found in local cache'
                )
            self._embedder = ArcFaceOnnxEmbedder(resolved)
            self.backend_name = name or self._embedder.backend_name

    def align(self, img_bgr: np.ndarray, landmarks_5: np.ndarray | None = None) -> np.ndarray:
        return prepare_arcface_crop(img_bgr, landmarks_5=landmarks_5, output_size=self.output_size)

    def embed(self, img_bgr: np.ndarray, landmarks_5: np.ndarray | None = None) -> np.ndarray:
        aligned = self.align(img_bgr, landmarks_5=landmarks_5)
        if hasattr(self._embedder, 'embed'):
            raw = self._embedder.embed(aligned)
        else:
            raw = self._embedder(aligned)
        return l2_normalize(raw)

    def similarity(
        self,
        original_bgr: np.ndarray,
        restored_bgr: np.ndarray,
        landmarks_in: np.ndarray | None = None,
        landmarks_out: np.ndarray | None = None,
    ) -> float:
        emb_in = self.embed(original_bgr, landmarks_5=landmarks_in)
        emb_out = self.embed(restored_bgr, landmarks_5=landmarks_out)
        return cosine_similarity(emb_in, emb_out)


def score_identity(
    evaluator,
    original_bgr: np.ndarray,
    restored_bgr: np.ndarray,
    landmarks_in: np.ndarray | None = None,
    landmarks_out: np.ndarray | None = None,
) -> float:
    """Dispatch similarity scoring to an evaluator object or plain callable."""
    if hasattr(evaluator, 'similarity'):
        return float(
            evaluator.similarity(
                original_bgr,
                restored_bgr,
                landmarks_in=landmarks_in,
                landmarks_out=landmarks_out,
            )
        )
    return float(evaluator(original_bgr, restored_bgr))


# ----------------------------------------- bounded per-face w auto-tuning


def tune_face_fidelity(
    original_face_bgr: np.ndarray,
    restore_fn,
    evaluator,
    *,
    w_min: float = DEFAULT_W_MIN,
    w_max: float = DEFAULT_W_MAX,
    threshold: float = DEFAULT_IDENTITY_THRESHOLD,
    max_steps: int = DEFAULT_TUNE_STEPS,
    strategy: str = 'binary',
    tolerance: float = 0.02,
    landmarks_in: np.ndarray | None = None,
    landmarks_out_fn=None,
) -> dict:
    """Find the strongest restoration (lowest w) meeting the ArcFace cosine floor.

    CodeFormer fidelity weight `w` increases faithfulness to the original face
    as it approaches 1.0 and increases generative restoration as it approaches
    0.0. When identity drifts below `threshold` at `w_min`, searches within
    `[w_min, w_max]` using bounded binary or grid search, falling back safely
    to the highest-similarity candidate if no `w` meets `threshold`.
    """
    if not (0.0 <= w_min <= w_max <= 1.0):
        raise ValueError(f'expected 0.0 <= w_min <= w_max <= 1.0, got [{w_min}, {w_max}]')
    if max_steps < 1:
        raise ValueError(f'max_steps must be >= 1, got {max_steps}')
    if strategy not in ('binary', 'grid'):
        raise ValueError(f'strategy must be "binary" or "grid", got {strategy!r}')

    steps: list[dict] = []
    best_overall: tuple[float, float, np.ndarray] | None = None  # (score, w, face)

    def _probe(w_val: float) -> tuple[np.ndarray, float]:
        nonlocal best_overall
        w_rounded = round(float(w_val), 4)
        candidate = restore_fn(w_rounded)
        lm_out = landmarks_out_fn(candidate) if landmarks_out_fn is not None else landmarks_in
        score = score_identity(
            evaluator,
            original_face_bgr,
            candidate,
            landmarks_in=landmarks_in,
            landmarks_out=lm_out,
        )
        steps.append({'w': w_rounded, 'cosine_similarity': round(score, 4)})
        if best_overall is None or (score, w_rounded) > (best_overall[0], best_overall[1]):
            best_overall = (score, w_rounded, candidate)
        return candidate, score

    def _build_result(face: np.ndarray, chosen_w: float, chosen_score: float, passed: bool, status: str) -> dict:
        return {
            'restored_face': face,
            'w_initial': round(float(w_min), 4),
            'w_chosen': round(float(chosen_w), 4),
            'cosine_similarity': round(float(chosen_score), 4),
            'threshold': round(float(threshold), 4),
            'passed': bool(passed),
            'status': status,
            'steps': steps,
        }

    if w_min == w_max or max_steps == 1:
        cand, score = _probe(w_min)
        passed = score >= threshold
        return _build_result(cand, w_min, score, passed, 'pass' if passed else 'fallback')

    if strategy == 'grid':
        grid = np.linspace(float(w_min), float(w_max), num=max_steps)
        for idx, w_val in enumerate(grid):
            cand, score = _probe(float(w_val))
            if score >= threshold:
                status = 'pass' if idx == 0 else 'tuned'
                return _build_result(cand, float(w_val), score, True, status)
        assert best_overall is not None
        return _build_result(best_overall[2], best_overall[1], best_overall[0], False, 'fallback')

    # Bounded binary search: check w_min first so clean faces finish in 1 pass.
    lo = float(w_min)
    hi = float(w_max)
    cand_lo, score_lo = _probe(lo)
    if score_lo >= threshold:
        return _build_result(cand_lo, lo, score_lo, True, 'pass')

    cand_hi, score_hi = _probe(hi)
    if score_hi < threshold:
        assert best_overall is not None
        return _build_result(best_overall[2], best_overall[1], best_overall[0], False, 'fallback')

    best_pass = (hi, score_hi, cand_hi)
    while len(steps) < max_steps and (hi - lo) > tolerance:
        mid = round((lo + hi) / 2.0, 4)
        if mid <= lo or mid >= hi:
            break
        cand_mid, score_mid = _probe(mid)
        if score_mid >= threshold:
            best_pass = (mid, score_mid, cand_mid)
            hi = mid
        else:
            lo = mid

    return _build_result(best_pass[2], best_pass[0], best_pass[1], True, 'tuned')
