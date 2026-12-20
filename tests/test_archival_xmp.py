"""CPU-only tests for lossless XMP preservation and 16-bit archival outputs.

Copyright (c) Christo Bosch (Booyaka101, cbosch101@gmail.com).
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import archival, immich, models, pipeline
from app import main as app_main

SAMPLE_XMP = (
    b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
    b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
    b'  <rdf:Description rdf:about=""\n'
    b'      xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
    b'      xmlns:custom="https://example.org/archive/1.0/">\n'
    b'    <dc:title>Oma &amp; Opa 1954</dc:title>\n'
    b'    <custom:ArchiveBox>Drawer-07</custom:ArchiveBox>\n'
    b'  </rdf:Description>\n'
    b'</rdf:RDF>\n'
    b'</x:xmpmeta>\n'
    b'<?xpacket end="w"?>'
)

SAMPLE_IPTC = b'\x1c\x02\x05\x00\x0bFamily Scan'


def _make_exif_bytes(with_orientation: bool = True) -> bytes:
    ex = Image.Exif()
    ex[306] = '1954:06:21 10:15:00'
    ex[271] = 'Kodak'
    if with_orientation:
        ex[274] = 6
    return ex.tobytes()


def _make_16bit_gradient() -> np.ndarray:
    """16-bit BGR image with unique low-byte values that 8-bit quantization would destroy."""
    arr = np.zeros((24, 32, 3), dtype=np.uint16)
    arr[:, :, 0] = np.linspace(101, 65003, 24 * 32, dtype=np.uint16).reshape(24, 32)
    arr[:, :, 1] = np.linspace(507, 42019, 24 * 32, dtype=np.uint16).reshape(24, 32)
    arr[:, :, 2] = np.linspace(13, 65531, 24 * 32, dtype=np.uint16).reshape(24, 32)
    return arr


def test_provenance_xmp_preserves_original_xml_losslessly():
    merged = archival.build_provenance_xmp(
        SAMPLE_XMP,
        {
            'version': '1.0.7',
            'source_hash': 'a' * 64,
            'preset': 'balanced',
            'w': 0.5,
            'w_final': 0.65,
            'output_format': 'tiff',
            'bit_depth': 16,
            'identity_qa_status': 'tuned',
            'identity_min_cosine': 0.7812,
        },
    )
    assert merged is not None
    text = merged.decode('utf-8')
    # Original custom namespace and escaped content preserved verbatim
    assert '<dc:title>Oma &amp; Opa 1954</dc:title>' in text
    assert '<custom:ArchiveBox>Drawer-07</custom:ArchiveBox>' in text
    assert '<shoebox:SourceHash>' + ('a' * 64) + '</shoebox:SourceHash>' in text
    assert '<shoebox:IdentityQAStatus>tuned</shoebox:IdentityQAStatus>' in text
    assert '<shoebox:BitDepth>16</shoebox:BitDepth>' in text
    assert '<stEvt:action>derived</stEvt:action>' in text

    # Resulting XML inside xpacket must be well-formed
    root = ET.fromstring(archival._extract_xml_root_for_validation(text))
    assert root.tag.endswith('xmpmeta')


def test_jpeg_lossless_exif_xmp_iptc_roundtrip(tmp_path):
    rgb = np.full((32, 32, 3), (180, 120, 60), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(
        buf,
        format='JPEG',
        quality=95,
        exif=_make_exif_bytes(with_orientation=True),
        xmp=SAMPLE_XMP,
    )
    jpeg_with_iptc, ok = archival.inject_jpeg_iptc(buf.getvalue(), SAMPLE_IPTC)
    assert ok is True
    src = tmp_path / 'source.jpg'
    src.write_bytes(jpeg_with_iptc)

    pkt = archival.extract_metadata(src)
    assert pkt.exif is not None
    assert pkt.xmp == SAMPLE_XMP
    assert pkt.iptc is not None and SAMPLE_IPTC in pkt.iptc

    out = archival.encode_archival_image(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        '.jpg',
        bit_depth=8,
        metadata=pkt,
        provenance={'version': '1.0.7', 'source_hash': 'b' * 64, 'preset': 'low'},
    )
    assert out.exif_embedded is True
    assert out.xmp_embedded is True
    assert out.iptc_embedded is True

    out_path = tmp_path / 'restored.jpg'
    out_path.write_bytes(out.data)
    with Image.open(out_path) as im:
        ex = im.getexif()
        assert ex.get(306) == '1954:06:21 10:15:00'
        assert 274 not in ex
        assert b'Drawer-07' in im.info['xmp']
        assert b'shoebox:SourceHash' in im.info['xmp']
        assert SAMPLE_IPTC in im.app['APP13']


def test_16bit_png_roundtrip_and_embedded_xmp_exif(tmp_path):
    img16 = _make_16bit_gradient()
    pkt = archival.MetadataPacket(exif=_make_exif_bytes(with_orientation=False), xmp=SAMPLE_XMP)

    out = archival.encode_archival_image(
        img16,
        '.png',
        bit_depth=16,
        metadata=pkt,
        provenance={'version': '1.0.7', 'preset': 'max', 'bit_depth': 16},
    )
    assert out.bit_depth == 16
    assert out.exif_embedded is True
    assert out.xmp_embedded is True

    decoded = cv2.imdecode(np.frombuffer(out.data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded.dtype == np.uint16
    assert np.array_equal(decoded, img16)

    out_path = tmp_path / 'archival16.png'
    out_path.write_bytes(out.data)
    assert archival.extract_xmp(out_path) == out.xmp_bytes
    with Image.open(out_path) as im:
        assert im.getexif().get(306) == '1954:06:21 10:15:00'
        assert 'Drawer-07' in im.info['XML:com.adobe.xmp']
        assert 'shoebox:BitDepth' in im.info['XML:com.adobe.xmp']


def test_16bit_and_8bit_tiff_roundtrip_xmp_exif_iptc(tmp_path):
    img16 = _make_16bit_gradient()
    pkt = archival.MetadataPacket(
        exif=_make_exif_bytes(with_orientation=False),
        xmp=SAMPLE_XMP,
        iptc=SAMPLE_IPTC,
    )

    out16 = archival.encode_archival_image(
        img16,
        '.tiff',
        bit_depth=16,
        metadata=pkt,
        provenance={'version': '1.0.7', 'preset': 'max', 'bit_depth': 16},
    )
    assert out16.bit_depth == 16
    assert out16.xmp_embedded is True
    assert out16.exif_embedded is True
    assert out16.iptc_embedded is True

    dec16 = cv2.imdecode(np.frombuffer(out16.data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert dec16.dtype == np.uint16
    assert np.array_equal(dec16, img16)

    tif_path = tmp_path / 'archival16.tiff'
    tif_path.write_bytes(out16.data)
    with Image.open(tif_path) as im:
        assert im.getexif().get(306) == '1954:06:21 10:15:00'
        assert b'Drawer-07' in im.tag_v2[700]
        assert b'shoebox:BitDepth' in im.tag_v2[700]
        assert im.tag_v2[33723] == SAMPLE_IPTC

    # 8-bit TIFF also embeds EXIF + XMP + IPTC
    img8 = np.full((24, 24, 3), (80, 120, 160), dtype=np.uint8)
    out8 = archival.encode_archival_image(
        img8,
        '.tif',
        bit_depth=8,
        metadata=pkt,
        provenance={'version': '1.0.7', 'preset': 'balanced'},
    )
    assert out8.xmp_embedded is True
    assert out8.iptc_embedded is True
    with Image.open(io.BytesIO(out8.data)) as im8:
        assert im8.getexif().get(306) == '1954:06:21 10:15:00'
        assert b'Drawer-07' in im8.tag_v2[700]


def test_avif_archival_encode_and_metadata(tmp_path):
    if not archival.codec_available('avif'):
        pytest.skip('AVIF codec not available in Pillow build')
    img = np.full((32, 32, 3), (40, 110, 200), dtype=np.uint8)
    pkt = archival.MetadataPacket(exif=_make_exif_bytes(with_orientation=False), xmp=SAMPLE_XMP)

    out = archival.encode_archival_image(
        img,
        '.avif',
        bit_depth=8,
        metadata=pkt,
        provenance={'version': '1.0.7', 'preset': 'balanced'},
    )
    assert out.ext == '.avif'
    assert out.exif_embedded is True
    assert out.xmp_embedded is True

    avif_path = tmp_path / 'restored.avif'
    avif_path.write_bytes(out.data)
    # pipeline.read_image_bgr Pillow fallback can also read AVIF scans
    read_back = pipeline.read_image_bgr(avif_path)
    assert read_back.shape == (32, 32, 3)
    assert archival.extract_xmp(avif_path) == out.xmp_bytes
    assert Image.open(avif_path).getexif().get(306) == '1954:06:21 10:15:00'


def test_jxl_missing_codec_error_and_graceful_fallback(monkeypatch):
    monkeypatch.setattr(archival, 'codec_available', lambda fmt: fmt.lower() not in ('.jxl', 'jxl'))
    img = np.full((16, 16, 3), (60, 120, 180), dtype=np.uint8)
    pkt = archival.MetadataPacket(exif=_make_exif_bytes(with_orientation=False), xmp=SAMPLE_XMP)

    with pytest.raises(archival.CodecUnavailableError, match='pillow-jxl-plugin'):
        archival.encode_archival_image(
            img,
            '.jxl',
            bit_depth=16,
            metadata=pkt,
            fallback_on_missing_codec=False,
        )

    fallback = archival.encode_archival_image(
        img,
        '.jxl',
        bit_depth=16,
        metadata=pkt,
        provenance={'version': '1.0.7', 'preset': 'max'},
        fallback_on_missing_codec=True,
    )
    assert fallback.ext == '.png'
    assert fallback.bit_depth == 16
    assert fallback.xmp_embedded is True
    assert any('JXL codec is not available' in w for w in fallback.warnings)


def test_jxl_registered_plugin_roundtrip_and_xmp_kwarg_fallback(monkeypatch):
    """Verify JXL code path when a Pillow JXL plugin is registered."""
    saved_calls = []

    def fake_jxl_save(im, fp, filename):
        info = dict(im.encoderinfo)
        saved_calls.append(info)
        if 'xmp' in info:
            raise TypeError('simulated plugin without xmp kwarg')
        fp.write(b'\x00\x00\x00\x0cJXL \r\n\x87\nfakejxl')

    monkeypatch.setitem(Image.SAVE, 'JXL', fake_jxl_save)
    img = np.full((16, 16, 3), (50, 100, 150), dtype=np.uint8)
    pkt = archival.MetadataPacket(exif=_make_exif_bytes(with_orientation=False), xmp=SAMPLE_XMP)

    out = archival.encode_archival_image(
        img,
        '.jxl',
        bit_depth=8,
        metadata=pkt,
        provenance={'version': '1.0.7'},
    )
    assert out.ext == '.jxl'
    assert out.data.startswith(b'\x00\x00\x00\x0cJXL ')
    assert out.xmp_embedded is False  # plugin rejected xmp -> triggers sidecar fallback
    assert out.xmp_bytes is not None and b'Drawer-07' in out.xmp_bytes
    assert saved_calls[0].get('lossless') is True


def test_sidecar_xmp_fallback_write_and_source_sidecar_read(tmp_path):
    # Write a container that cannot embed XMP natively (.bmp)
    img = np.full((16, 16, 3), (90, 140, 210), dtype=np.uint8)
    pkt = archival.MetadataPacket(xmp=SAMPLE_XMP)
    out_path, encoded, xmp_sidecar = archival.save_archival_image(
        tmp_path / 'scan_restored.bmp',
        img,
        metadata=pkt,
        provenance={'version': '1.0.7', 'preset': 'low'},
    )
    assert out_path.is_file()
    assert encoded.xmp_embedded is False
    assert xmp_sidecar is not None and xmp_sidecar.is_file()
    assert xmp_sidecar.name == 'scan_restored.xmp'
    assert b'Drawer-07' in xmp_sidecar.read_bytes()
    assert b'shoebox:Preset' in xmp_sidecar.read_bytes()

    # Source `.xmp` sidecar next to a plain image is automatically picked up
    extracted = archival.extract_xmp(out_path)
    assert extracted == xmp_sidecar.read_bytes()


class _NoFaceHelper:
    face_detector = None

    def __init__(self):
        self.cropped_faces: list = []

    def clean_all(self):
        pass

    def set_upscale_factor(self, _factor):
        pass

    def read_image(self, _img):
        pass

    def get_face_landmarks_5(self, **_kwargs):
        return 0

    def align_warp_face(self):
        pass


def test_pipeline_archival_16bit_tiff_and_default_jpeg_compat(tmp_path, monkeypatch):
    # Source JPEG with EXIF + XMP + IPTC
    rgb = np.full((32, 32, 3), (200, 100, 40), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(
        buf,
        format='JPEG',
        quality=95,
        exif=_make_exif_bytes(with_orientation=True),
        xmp=SAMPLE_XMP,
    )
    raw, _ = archival.inject_jpeg_iptc(buf.getvalue(), SAMPLE_IPTC)
    src = tmp_path / 'heirloom.jpg'
    src.write_bytes(raw)

    monkeypatch.setattr(models, 'get_codeformer', lambda: (_NoFaceHelper(), None))
    monkeypatch.setattr(models, 'get_device', lambda: 'cpu')
    monkeypatch.setattr(models, 'unload', lambda *a: None)
    monkeypatch.setattr(pipeline, '_count_faces', lambda _img, _det: 0)

    # 1. Default behavior stays 8-bit JPEG
    default_out = {}
    pipeline.run_pipeline(
        [src],
        'balanced',
        colorize=False,
        upscale_bg=False,
        sink=lambda name, stem, ext, h, meta, data: default_out.update(ext=ext, meta=meta, data=data),
    )
    assert default_out['ext'] == '.jpg'
    assert default_out['meta']['archival']['bit_depth'] == 8
    assert default_out['meta']['archival']['xmp_embedded'] is True

    # 2. Archival 16-bit TIFF preserves XMP/EXIF/IPTC + writes 16-bit pixels
    tiff_out = {}
    pipeline.run_pipeline(
        [src],
        'balanced',
        colorize=False,
        upscale_bg=False,
        sink=lambda name, stem, ext, h, meta, data: tiff_out.update(ext=ext, meta=meta, data=data),
        output_format='tiff',
        bit_depth=16,
    )
    assert tiff_out['ext'] == '.tiff'
    assert tiff_out['meta']['archival']['bit_depth'] == 16
    assert tiff_out['meta']['archival']['xmp_embedded'] is True
    assert tiff_out['meta']['archival']['iptc_embedded'] is True
    dec = cv2.imdecode(np.frombuffer(tiff_out['data'], np.uint8), cv2.IMREAD_UNCHANGED)
    assert dec.dtype == np.uint16
    with Image.open(io.BytesIO(tiff_out['data'])) as im:
        assert im.getexif().get(306) == '1954:06:21 10:15:00'
        assert 274 not in im.getexif()
        assert b'Drawer-07' in im.tag_v2[700]
        assert b'shoebox:BitDepth>16<' in im.tag_v2[700]


def test_immich_archival_mimes_and_xmp_sidecar_upload(tmp_path):
    captured_calls = []

    class SpySession:
        def __init__(self):
            self.headers = {}

        def post(self, url, data=None, files=None, timeout=None):
            part_info = [(field, fname, mime) for field, (fname, _fh, mime) in files]
            captured_calls.append({'mime': data['mimeType'], 'parts': part_info})

            class Resp:
                status_code = 201

                def json(self):
                    return {'id': 'asset-1'}

            return Resp()

    client = immich.ImmichClient('http://localhost:2283', 'key', session=SpySession())

    for fname, expected_mime in (
        ('a_restored.avif', 'image/avif'),
        ('b_restored.jxl', 'image/jxl'),
        ('c_restored.tiff', 'image/tiff'),
    ):
        photo = tmp_path / fname
        photo.write_bytes(b'data')
        if fname.endswith('.jxl'):
            (tmp_path / 'b_restored.xmp').write_bytes(SAMPLE_XMP)
        client.upload(photo)
        last = captured_calls[-1]
        assert last['mime'] == expected_mime
        if fname.endswith('.jxl'):
            assert any(field == 'sidecarData' and fn == 'b_restored.xmp' for field, fn, _ in last['parts'])
        else:
            assert len(last['parts']) == 1


def test_api_archival_validation_and_export_xmp_sidecar(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    results.mkdir()
    folder = tmp_path / 'scans'
    folder.mkdir()
    img = np.full((24, 24, 3), (80, 130, 200), dtype=np.uint8)
    cv2.imwrite(str(folder / 'scan.jpg'), img)

    monkeypatch.setattr(app_main, 'RESULTS_DIR', results)
    monkeypatch.setattr(app_main, 'JOBS', {})
    monkeypatch.setattr(app_main, '_active_job_id', None)
    monkeypatch.setattr(models, 'get_codeformer', lambda: (_NoFaceHelper(), None))
    monkeypatch.setattr(models, 'get_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(models, 'unload', lambda *a: None)
    monkeypatch.setattr(pipeline, '_count_faces', lambda _img, _det: 0)

    with TestClient(app_main.app) as client:
        # Invalid format and bit depth rejected
        r = client.post('/jobs', json={'folder': str(folder), 'output_format': 'heic'})
        assert r.status_code == 400
        r = client.post('/jobs', json={'folder': str(folder), 'bit_depth': 32})
        assert r.status_code == 400
        r = client.post('/jobs', json={'folder': str(folder), 'w_min': 0.9, 'w_max': 0.2})
        assert r.status_code == 400

        # Unavailable JXL rejected without fallback
        monkeypatch.setattr(archival, 'codec_available', lambda fmt: fmt.lower() not in ('.jxl', 'jxl'))
        r = client.post('/jobs', json={'folder': str(folder), 'output_format': 'jxl'})
        assert r.status_code == 400

        # Valid 16-bit TIFF job succeeds and exports cleanly (including manual .xmp sidecar)
        r = client.post('/jobs', json={
            'folder': str(folder),
            'preset': 'low',
            'colorize': False,
            'output_format': 'tiff',
            'bit_depth': 16,
        })
        assert r.status_code == 200
        job_id = r.json()['job_id']
        deadline = time.time() + 15
        while time.time() < deadline:
            st = client.get('/status', params={'job_id': job_id}).json()['job']
            if st['status'] in ('done', 'error'):
                break
            time.sleep(0.05)
        assert st['status'] == 'done'
        out_name = st['results'][0]['output']
        assert out_name.endswith('.tiff')

        # Place an adjacent .xmp sidecar in restored/ and confirm /export copies it too
        restored_dir = results / job_id / 'restored'
        sidecar = restored_dir / f'{Path(out_name).stem}.xmp'
        sidecar.write_bytes(SAMPLE_XMP)
        exp = client.post('/export', json={'job_id': job_id})
        assert exp.status_code == 200
        export_dir = results / job_id / 'export'
        assert (export_dir / out_name).is_file()
        assert (export_dir / sidecar.name).is_file()
