"""Archival metadata preservation and 16-bit/modern-codec encoding for shoebox.

Copyright (c) Christo Bosch (Booyaka101, cbosch101@gmail.com).

Handles lossless extraction and re-embedding of EXIF, XMP, IPTC, and ICC
profiles across JPEG, 8-bit/16-bit PNG, 8-bit/16-bit TIFF, AVIF, and JXL.
When a target container cannot natively embed XMP, emits the merged XMP packet
so callers can write an adjacent `.xmp` sidecar file without losing metadata.
"""

from __future__ import annotations

import io
import logging
import mimetypes
import re
import struct
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import cv2
import numpy as np
from PIL import Image, PngImagePlugin, UnidentifiedImageError

_PIL_READ_ERRORS = (OSError, ValueError, KeyError, TypeError, struct.error, UnidentifiedImageError)

log = logging.getLogger(__name__)

ORIENTATION_TAG = 274  # baked into pixels by decode; stripped on export

SUPPORTED_OUTPUT_FORMATS = (
    'auto',
    'jpeg',
    'jpg',
    'png',
    'tiff',
    'tif',
    'avif',
    'jxl',
)

FORMAT_TO_EXT = {
    'jpeg': '.jpg',
    'jpg': '.jpg',
    'png': '.png',
    'tiff': '.tiff',
    'tif': '.tif',
    'avif': '.avif',
    'jxl': '.jxl',
}

EXT_TO_PIL_FORMAT = {
    '.jpg': 'JPEG',
    '.jpeg': 'JPEG',
    '.png': 'PNG',
    '.tif': 'TIFF',
    '.tiff': 'TIFF',
    '.bmp': 'BMP',
    '.webp': 'WEBP',
    '.avif': 'AVIF',
    '.jxl': 'JXL',
}

ARCHIVAL_MIME_TYPES = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.tif': 'image/tiff',
    '.tiff': 'image/tiff',
    '.bmp': 'image/bmp',
    '.webp': 'image/webp',
    '.avif': 'image/avif',
    '.jxl': 'image/jxl',
    '.xmp': 'application/rdf+xml',
}

_XMP_APP1_PREFIX = b'http://ns.adobe.com/xap/1.0/\x00'
_PNG_SIG = b'\x89PNG\r\n\x1a\n'
_PNG_XMP_KEYWORD = b'XML:com.adobe.xmp'
_PHOTOSHOP_PREFIX = b'Photoshop 3.0\x00'

# Structural TIFF tags that must never be overwritten when copying EXIF tags.
_TIFF_STRUCTURAL_TAGS = {
    254, 255, 256, 257, 258, 259, 262, 266, 273, 274, 277, 278, 279,
    284, 317, 320, 322, 323, 324, 325, 338, 339,
}

# Safe baseline EXIF IFD0 ASCII tags to preserve in 16-bit TIFF IFD0.
_TIFF_EXIF_ASCII_TAGS = (270, 271, 272, 305, 306, 315, 33432)

# Pointer tags copied as relocated TIFF LONG SubIFDs into 16-bit TIFF IFD0.
_TIFF_SUBIFD_TAGS = (34665, 34853)
_TIFF_INTEROP_TAG = 40965

_TIFF_TYPE_SIZES = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    6: 1,   # SBYTE
    7: 1,   # UNDEFINED
    8: 2,   # SSHORT
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
    11: 4,  # FLOAT
    12: 8,  # DOUBLE
}

_TIFF_TYPE_SWAP_FMT = {
    3: ('H', 2),
    4: ('I', 4),
    5: ('II', 8),
    8: ('h', 2),
    9: ('i', 4),
    10: ('ii', 8),
    11: ('f', 4),
    12: ('d', 8),
}


class CodecUnavailableError(RuntimeError):
    """Raised when an optional archival codec (such as AVIF or JXL) is absent."""


@dataclass
class MetadataPacket:
    """Lossless container for raw metadata packets extracted from a scan."""

    exif: bytes | None = None
    xmp: bytes | None = None
    iptc: bytes | None = None
    icc_profile: bytes | None = None


@dataclass
class EncodedImage:
    """Result of archival image encoding, including metadata embed status."""

    data: bytes
    ext: str
    format_name: str
    bit_depth: int
    xmp_embedded: bool
    xmp_bytes: bytes | None = None
    exif_embedded: bool = False
    iptc_embedded: bool = False
    codec: str = 'pillow'
    warnings: list[str] = field(default_factory=list)


def mime_type_for_path(path: Path) -> str:
    """Return canonical lowercase MIME type for archival and standard formats."""
    ext = Path(path).suffix.lower()
    if ext in ARCHIVAL_MIME_TYPES:
        return ARCHIVAL_MIME_TYPES[ext]
    guessed = mimetypes.guess_type(Path(path).name)[0]
    return guessed.lower() if guessed else 'application/octet-stream'


def _try_register_optional_codec(fmt: str) -> None:
    """Attempt lazy import of optional Pillow codec plugins without failing."""
    if fmt == 'AVIF' and ('AVIF' not in Image.SAVE or 'AVIF' not in Image.OPEN):
        for mod_name in ('pillow_avif',):
            try:
                __import__(mod_name)
            except ImportError:
                continue
    elif fmt == 'JXL' and ('JXL' not in Image.SAVE or 'JXL' not in Image.OPEN):
        for mod_name in ('pillow_jxl', 'jxlpy'):
            try:
                __import__(mod_name)
            except ImportError:
                continue


def register_optional_codecs() -> None:
    """Initialize Pillow and attempt lazy registration of optional AVIF/JXL plugins."""
    Image.init()
    for fmt in ('AVIF', 'JXL'):
        _try_register_optional_codec(fmt)


def codec_available(fmt_or_ext: str) -> bool:
    """Check whether encoding support for a format or extension is available."""
    key = fmt_or_ext.strip().lower()
    if key == 'auto':
        return True
    ext = key if key.startswith('.') else FORMAT_TO_EXT.get(key)
    if ext is None:
        return False
    pil_fmt = EXT_TO_PIL_FORMAT.get(ext)
    if pil_fmt is None:
        return False
    if pil_fmt in ('JPEG', 'PNG', 'TIFF', 'BMP', 'WEBP'):
        return True
    Image.init()
    _try_register_optional_codec(pil_fmt)
    return pil_fmt in Image.SAVE


def resolve_output_ext(source_ext: str, output_format: str = 'auto') -> str:
    """Resolve the target file extension for a source scan and output format."""
    fmt = (output_format or 'auto').strip().lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f'unsupported output_format {output_format!r}; '
            f'must be one of {SUPPORTED_OUTPUT_FORMATS}'
        )
    if fmt == 'auto':
        return '.jpg' if source_ext.lower() in ('.jpg', '.jpeg') else '.png'
    return FORMAT_TO_EXT[fmt]


def sidecar_xmp_path(image_path: Path) -> Path:
    """Return canonical `.xmp` sidecar path matching shoebox's `.json` scheme."""
    p = Path(image_path)
    return p.parent / f'{p.stem}.xmp'


def find_xmp_sidecar(image_path: Path) -> Path | None:
    """Locate an adjacent `.xmp` sidecar using `<file>.xmp` or `<stem>.xmp`."""
    p = Path(image_path)
    candidates = (
        p.parent / f'{p.name}.xmp',
        p.parent / f'{p.stem}.xmp',
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def write_xmp_sidecar(image_path: Path, xmp_bytes: bytes) -> Path:
    """Write raw XMP XML bytes to the adjacent `.xmp` sidecar file."""
    target = sidecar_xmp_path(image_path)
    target.write_bytes(xmp_bytes)
    return target


# ---------------------------------------------------------------- extraction


def _iter_jpeg_segments(raw: bytes):
    """Yield (marker_byte, payload_bytes) tuples from a JPEG byte stream."""
    if len(raw) < 4 or raw[:2] != b'\xff\xd8':
        return
    pos = 2
    n = len(raw)
    while pos + 4 <= n:
        if raw[pos] != 0xFF:
            break
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if marker == 0xDA:  # Start of Scan
            break
        if pos + 2 > n:
            break
        seg_len = struct.unpack('>H', raw[pos:pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            break
        yield marker, raw[pos + 2:pos + seg_len]
        pos += seg_len


def _extract_xmp_from_png_bytes(raw: bytes) -> bytes | None:
    """Scan PNG iTXt chunks for an uncompressed or compressed XMP packet."""
    if not raw.startswith(_PNG_SIG):
        return None
    pos = len(_PNG_SIG)
    n = len(raw)
    while pos + 12 <= n:
        length = struct.unpack('>I', raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > n:
            break
        if ctype == b'iTXt':
            chunk = raw[data_start:data_end]
            prefix = _PNG_XMP_KEYWORD + b'\x00'
            if chunk.startswith(prefix):
                rest = chunk[len(prefix):]
                if len(rest) >= 2:
                    comp_flag = rest[0]
                    after_flags = rest[2:]
                    parts = after_flags.split(b'\x00', 2)
                    if len(parts) == 3:
                        text_bytes = parts[2]
                        if comp_flag == 1:
                            try:
                                text_bytes = zlib.decompress(text_bytes)
                            except zlib.error:
                                return None
                        return text_bytes or None
        pos = data_end + 4
    return None


def _extract_xmp_from_raw(raw: bytes) -> bytes | None:
    """Fallback raw scanner for XMP packets in JPEG APP1 or PNG iTXt."""
    if raw.startswith(b'\xff\xd8'):
        for marker, payload in _iter_jpeg_segments(raw):
            if marker == 0xE1 and payload.startswith(_XMP_APP1_PREFIX):
                return payload[len(_XMP_APP1_PREFIX):] or None
    elif raw.startswith(_PNG_SIG):
        return _extract_xmp_from_png_bytes(raw)
    return None


def _extract_iptc_from_raw_jpeg(raw: bytes) -> bytes | None:
    """Extract raw APP13 Photoshop/IPTC payload from a JPEG stream."""
    if not raw.startswith(b'\xff\xd8'):
        return None
    for marker, payload in _iter_jpeg_segments(raw):
        if marker == 0xED and payload:
            return payload
    return None


def extract_exif(path: Path | str) -> bytes | None:
    """Extract source EXIF bytes with the Orientation tag removed."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None
            exif.pop(ORIENTATION_TAG, None)
            return exif.tobytes() or None
    except _PIL_READ_ERRORS as err:
        log.debug('no EXIF read from %s: %s', path, err)
        return None


def extract_xmp(path: Path | str) -> bytes | None:
    """Extract raw XMP XML bytes from an image container or adjacent `.xmp`."""
    p = Path(path)
    try:
        with Image.open(p) as im:
            raw_xmp = im.info.get('xmp')
            if raw_xmp:
                return raw_xmp if isinstance(raw_xmp, bytes) else raw_xmp.encode('utf-8')
            png_xmp = im.info.get('XML:com.adobe.xmp')
            if png_xmp:
                return png_xmp if isinstance(png_xmp, bytes) else png_xmp.encode('utf-8')
            tag_v2 = getattr(im, 'tag_v2', None)
            if tag_v2 is not None and 700 in tag_v2:
                val = tag_v2[700]
                if isinstance(val, (bytes, bytearray)):
                    return bytes(val)
                if isinstance(val, str):
                    return val.encode('utf-8')
    except _PIL_READ_ERRORS as err:
        log.debug('Pillow XMP probe failed for %s: %s', p, err)

    try:
        raw_bytes = p.read_bytes()
        found = _extract_xmp_from_raw(raw_bytes)
        if found:
            return found
    except OSError as err:
        log.debug('raw XMP read failed for %s: %s', p, err)

    sidecar = find_xmp_sidecar(p)
    if sidecar is not None:
        try:
            data = sidecar.read_bytes()
            if data.strip():
                return data
        except OSError as err:
            log.debug('sidecar XMP read failed for %s: %s', sidecar, err)
    return None


def extract_iptc(path: Path | str) -> bytes | None:
    """Extract raw IPTC/APP13 bytes losslessly from JPEG or TIFF."""
    p = Path(path)
    try:
        with Image.open(p) as im:
            app = getattr(im, 'app', None)
            if isinstance(app, dict) and app.get('APP13'):
                return bytes(app['APP13'])
            tag_v2 = getattr(im, 'tag_v2', None)
            if tag_v2 is not None:
                for tag_id in (33723, 34377):
                    if tag_id in tag_v2:
                        val = tag_v2[tag_id]
                        if isinstance(val, (bytes, bytearray)):
                            return bytes(val)
    except _PIL_READ_ERRORS as err:
        log.debug('Pillow IPTC probe failed for %s: %s', p, err)

    try:
        return _extract_iptc_from_raw_jpeg(p.read_bytes())
    except OSError:
        return None


def extract_metadata(path: Path | str) -> MetadataPacket:
    """Extract EXIF (minus orientation), XMP, IPTC, and ICC profile."""
    p = Path(path)
    icc_profile = None
    try:
        with Image.open(p) as im:
            icc = im.info.get('icc_profile')
            if isinstance(icc, (bytes, bytearray)) and icc:
                icc_profile = bytes(icc)
    except _PIL_READ_ERRORS as err:
        log.debug('ICC profile read skipped for %s: %s', p, err)
    return MetadataPacket(
        exif=extract_exif(p),
        xmp=extract_xmp(p),
        iptc=extract_iptc(p),
        icc_profile=icc_profile,
    )


# ------------------------------------------------------------ XMP provenance


def _format_provenance_description(provenance: dict) -> str:
    """Build a self-contained rdf:Description block recording restoration provenance."""
    version = str(provenance.get('version', 'unknown'))
    when = str(
        provenance.get('timestamp')
        or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    )
    tool_name = f'shoebox {version}'

    attrs = [
        'rdf:about=""',
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/"',
        'xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"',
        'xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#"',
        'xmlns:shoebox="https://github.com/Booyaka101/shoebox/ns/1.0/"',
    ]

    scalar_fields = [
        ('xmp:CreatorTool', tool_name),
        ('shoebox:SourceHash', provenance.get('source_hash')),
        ('shoebox:Preset', provenance.get('preset')),
        ('shoebox:FidelityWeight', provenance.get('w')),
        ('shoebox:FidelityWeightFinal', provenance.get('w_final')),
        ('shoebox:OutputFormat', provenance.get('output_format')),
        ('shoebox:BitDepth', provenance.get('bit_depth')),
        ('shoebox:ColorizeModel', provenance.get('colorize_model')),
        ('shoebox:FaceRestoreModel', provenance.get('face_restore_model')),
        ('shoebox:BgUpscaleModel', provenance.get('bg_upscale_model')),
        ('shoebox:IdentityQAStatus', provenance.get('identity_qa_status')),
        ('shoebox:IdentityMinCosine', provenance.get('identity_min_cosine')),
    ]

    lines = [f'  <rdf:Description {" ".join(attrs)}>']
    for tag, value in scalar_fields:
        if value is None:
            continue
        lines.append(f'    <{tag}>{escape(str(value))}</{tag}>')

    params_parts = []
    for key in ('preset', 'w', 'w_final', 'output_format', 'bit_depth', 'identity_qa_status'):
        val = provenance.get(key)
        if val is not None:
            params_parts.append(f'{key}={val}')
    params_str = ', '.join(params_parts)

    lines.extend([
        '    <xmpMM:History>',
        '      <rdf:Seq>',
        '        <rdf:li rdf:parseType="Resource">',
        '          <stEvt:action>derived</stEvt:action>',
        f'          <stEvt:softwareAgent>{escape(tool_name)}</stEvt:softwareAgent>',
        f'          <stEvt:when>{escape(when)}</stEvt:when>',
        f'          <stEvt:parameters>{escape(params_str)}</stEvt:parameters>',
        '        </rdf:li>',
        '      </rdf:Seq>',
        '    </xmpMM:History>',
        '  </rdf:Description>',
    ])
    return '\n'.join(lines)


def _extract_xml_root_for_validation(xmp_text: str) -> str:
    """Strip <?xpacket ...?> processing instructions for XML validation."""
    return re.sub(r'<\?xpacket\b[^?]*\?>', '', xmp_text).strip()


def build_provenance_xmp(
    source_xmp: bytes | None,
    provenance: dict | None = None,
) -> bytes | None:
    """Merge restoration provenance into source XMP losslessly.

    When `source_xmp` is present and contains a valid `</rdf:RDF>` closing tag,
    all original XML bytes, prefixes, and custom tags are kept verbatim and a
    new `<rdf:Description>` block is inserted right before `</rdf:RDF>`.
    """
    if source_xmp is None and not provenance:
        return None
    if not provenance:
        return source_xmp

    desc_block = _format_provenance_description(provenance)
    if source_xmp:
        try:
            src_text = source_xmp.decode('utf-8')
        except UnicodeDecodeError:
            src_text = source_xmp.decode('utf-8', errors='replace')
        close_match = re.search(r'</rdf:RDF\s*>', src_text)
        if close_match is not None:
            merged = (
                src_text[:close_match.start()]
                + '\n'
                + desc_block
                + '\n'
                + src_text[close_match.start():]
            )
            try:
                ET.fromstring(_extract_xml_root_for_validation(merged))
                return merged.encode('utf-8')
            except ET.ParseError as err:
                log.warning('source XMP merge validation failed (%s); keeping source XMP', err)
                return source_xmp

    packet = (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        f'{desc_block}\n'
        '</rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>'
    )
    return packet.encode('utf-8')


# ---------------------------------------------------- pixel depth conversion


def promote_to_16bit(img_bgr: np.ndarray) -> np.ndarray:
    """Convert an image array to lossless uint16 full dynamic range [0, 65535]."""
    if img_bgr.dtype == np.uint16:
        return img_bgr
    if img_bgr.dtype == np.uint8:
        return img_bgr.astype(np.uint16) * np.uint16(257)
    if np.issubdtype(img_bgr.dtype, np.floating):
        clipped = np.clip(img_bgr, 0.0, 1.0)
        return np.round(clipped * 65535.0).astype(np.uint16)
    return np.clip(img_bgr, 0, 65535).astype(np.uint16)


def normalize_to_8bit(img_bgr: np.ndarray) -> np.ndarray:
    """Convert an image array to uint8 [0, 255]."""
    if img_bgr.dtype == np.uint8:
        return img_bgr
    if img_bgr.dtype == np.uint16:
        return np.round(img_bgr.astype(np.float32) / 257.0).astype(np.uint8)
    if np.issubdtype(img_bgr.dtype, np.floating):
        clipped = np.clip(img_bgr, 0.0, 1.0)
        return np.round(clipped * 255.0).astype(np.uint8)
    return np.clip(img_bgr, 0, 255).astype(np.uint8)


# -------------------------------------------------- container chunk injection


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack('>I', len(data)) + chunk_type + data + struct.pack('>I', crc)


def inject_png_metadata(
    png_bytes: bytes,
    *,
    exif_bytes: bytes | None = None,
    xmp_bytes: bytes | None = None,
    icc_profile: bytes | None = None,
) -> tuple[bytes, bool, bool]:
    """Inject standard eXIf, iTXt (XMP), and iCCP chunks into a PNG stream.

    Returns `(patched_bytes, exif_embedded, xmp_embedded)`. Works identically
    for both 8-bit and 16-bit PNG payloads.
    """
    if not png_bytes.startswith(_PNG_SIG) or len(png_bytes) < 33:
        return png_bytes, False, False

    ihdr_len = struct.unpack('>I', png_bytes[8:12])[0]
    insert_at = 8 + 12 + ihdr_len
    if insert_at > len(png_bytes):
        return png_bytes, False, False

    extra_chunks = []
    exif_embedded = False
    xmp_embedded = False

    if icc_profile:
        compressed_icc = zlib.compress(icc_profile)
        extra_chunks.append(_make_png_chunk(b'iCCP', b'ICC Profile\x00\x00' + compressed_icc))

    if exif_bytes:
        exif_tiff = exif_bytes[6:] if exif_bytes.startswith(b'Exif\x00\x00') else exif_bytes
        if exif_tiff:
            extra_chunks.append(_make_png_chunk(b'eXIf', exif_tiff))
            exif_embedded = True

    if xmp_bytes:
        # iTXt format: keyword\0 + compression_flag(0) + method(0) + lang\0 + translated\0 + text
        itxt_payload = _PNG_XMP_KEYWORD + b'\x00\x00\x00\x00\x00' + xmp_bytes
        extra_chunks.append(_make_png_chunk(b'iTXt', itxt_payload))
        xmp_embedded = True

    if not extra_chunks:
        return png_bytes, False, False

    patched = png_bytes[:insert_at] + b''.join(extra_chunks) + png_bytes[insert_at:]
    return patched, exif_embedded, xmp_embedded


def _extract_exif_ascii_tags(exif_bytes: bytes) -> dict[int, bytes]:
    """Extract safe baseline ASCII IFD0 tags from raw EXIF bytes."""
    tags: dict[int, bytes] = {}
    try:
        ex = Image.Exif()
        ex.load(exif_bytes)
        for tag_id in _TIFF_EXIF_ASCII_TAGS:
            val = ex.get(tag_id)
            if isinstance(val, str) and val:
                tags[tag_id] = val.encode('utf-8') + b'\x00'
            elif isinstance(val, bytes) and val:
                tags[tag_id] = val if val.endswith(b'\x00') else val + b'\x00'
    except _PIL_READ_ERRORS as err:
        log.debug('EXIF ASCII tag extraction skipped: %s', err)
    return tags


def _parse_tiff_header(blob: bytes) -> tuple[str, int] | None:
    """Parse TIFF byte order and IFD0 offset, returning None on invalid headers."""
    if len(blob) < 8 or blob[:2] not in (b'II', b'MM'):
        return None
    endian = '<' if blob[:2] == b'II' else '>'
    magic, ifd_off = struct.unpack(endian + 'HI', blob[2:8])
    if magic != 42 or ifd_off + 2 > len(blob):
        return None
    return endian, ifd_off


def _swap_tiff_values(payload: bytes, tiff_type: int, src_endian: str, dst_endian: str) -> bytes:
    """Convert typed TIFF value bytes between little-endian and big-endian order."""
    if src_endian == dst_endian or tiff_type not in _TIFF_TYPE_SWAP_FMT:
        return payload
    fmt, unit_bytes = _TIFF_TYPE_SWAP_FMT[tiff_type]
    if len(payload) % unit_bytes != 0:
        return payload
    out = bytearray(len(payload))
    for off in range(0, len(payload), unit_bytes):
        vals = struct.unpack_from(src_endian + fmt, payload, off)
        struct.pack_into(dst_endian + fmt, out, off, *vals)
    return bytes(out)


def _relocate_tiff_ifd(
    src: bytes,
    src_endian: str,
    src_ifd_off: int,
    dst_buf: bytearray,
    dst_endian: str,
    visited: set[int],
    nested_pointer_tags: tuple[int, ...] = (),
) -> int | None:
    """Copy a TIFF SubIFD into dst_buf with relocated offsets and target endianness."""
    if src_ifd_off in visited or src_ifd_off + 2 > len(src):
        return None
    visited.add(src_ifd_off)
    num_entries = struct.unpack_from(src_endian + 'H', src, src_ifd_off)[0]
    if num_entries == 0 or src_ifd_off + 2 + num_entries * 12 > len(src):
        return None

    relocated: list[tuple[int, int, int, int]] = []
    for i in range(num_entries):
        pos = src_ifd_off + 2 + i * 12
        tag, typ, cnt = struct.unpack_from(src_endian + 'HHI', src, pos)
        raw_val = src[pos + 8:pos + 12]
        if tag == ORIENTATION_TAG or cnt == 0:
            continue
        if tag in nested_pointer_tags:
            if cnt == 1 and typ in (3, 4):
                fmt = 'H' if typ == 3 else 'I'
                child_off = struct.unpack_from(src_endian + fmt, raw_val, 0)[0]
                new_child = _relocate_tiff_ifd(
                    src, src_endian, child_off, dst_buf, dst_endian, visited, ()
                )
                if new_child is not None:
                    relocated.append((tag, 4, 1, new_child))
            continue

        unit_size = _TIFF_TYPE_SIZES.get(typ)
        if unit_size is None:
            continue
        total_bytes = unit_size * cnt
        if total_bytes <= 4:
            payload = _swap_tiff_values(raw_val[:total_bytes], typ, src_endian, dst_endian)
            val_int = struct.unpack(dst_endian + 'I', payload.ljust(4, b'\x00'))[0]
        else:
            src_val_off = struct.unpack(src_endian + 'I', raw_val)[0]
            if src_val_off + total_bytes > len(src):
                continue
            payload = _swap_tiff_values(
                src[src_val_off:src_val_off + total_bytes], typ, src_endian, dst_endian
            )
            if len(dst_buf) % 2:
                dst_buf.append(0)
            val_int = len(dst_buf)
            dst_buf.extend(payload)
        relocated.append((tag, typ, cnt, val_int))

    if not relocated:
        return None
    if len(dst_buf) % 2:
        dst_buf.append(0)
    new_ifd_off = len(dst_buf)
    relocated.sort(key=lambda item: item[0])
    dst_buf.extend(struct.pack(dst_endian + 'H', len(relocated)))
    for tag, typ, cnt, val in relocated:
        dst_buf.extend(struct.pack(dst_endian + 'HHII', tag, typ, cnt, val))
    dst_buf.extend(struct.pack(dst_endian + 'I', 0))
    return new_ifd_off


def _relocate_exif_subifds(
    exif_bytes: bytes,
    dst_buf: bytearray,
    dst_endian: str,
) -> dict[int, int]:
    """Extract and relocate EXIF SubIFD (34665) and GPS IFD (34853) from EXIF bytes."""
    raw = exif_bytes[6:] if exif_bytes.startswith(b'Exif\x00\x00') else exif_bytes
    header = _parse_tiff_header(raw)
    if header is None:
        return {}
    src_endian, ifd0_off = header
    num_entries = struct.unpack_from(src_endian + 'H', raw, ifd0_off)[0]
    if ifd0_off + 2 + num_entries * 12 > len(raw):
        return {}

    visited: set[int] = {ifd0_off}
    subifd_offsets: dict[int, int] = {}
    for i in range(num_entries):
        pos = ifd0_off + 2 + i * 12
        tag, typ, cnt = struct.unpack_from(src_endian + 'HHI', raw, pos)
        if tag not in _TIFF_SUBIFD_TAGS or cnt != 1 or typ not in (3, 4):
            continue
        fmt = 'H' if typ == 3 else 'I'
        src_sub_off = struct.unpack_from(src_endian + fmt, raw, pos + 8)[0]
        nested = (_TIFF_INTEROP_TAG,) if tag == 34665 else ()
        new_off = _relocate_tiff_ifd(
            raw, src_endian, src_sub_off, dst_buf, dst_endian, visited, nested
        )
        if new_off is not None:
            subifd_offsets[tag] = new_off
    return subifd_offsets


def inject_tiff_metadata(
    tiff_bytes: bytes,
    *,
    exif_bytes: bytes | None = None,
    xmp_bytes: bytes | None = None,
    iptc_bytes: bytes | None = None,
    icc_profile: bytes | None = None,
) -> tuple[bytes, bool, bool, bool]:
    """Append XMP (700), IPTC (33723), ICC (34675), EXIF ASCII, and SubIFD/GPS tags.

    Preserves 16-bit (or 8-bit) pixel strips verbatim without recompression.
    Returns `(patched_bytes, exif_embedded, xmp_embedded, iptc_embedded)`.
    """
    header = _parse_tiff_header(tiff_bytes)
    if header is None:
        return tiff_bytes, False, False, False
    endian, ifd_off = header

    num_entries = struct.unpack(endian + 'H', tiff_bytes[ifd_off:ifd_off + 2])[0]
    ifd_end = ifd_off + 2 + num_entries * 12
    if ifd_end + 4 > len(tiff_bytes):
        return tiff_bytes, False, False, False

    entries: dict[int, tuple[int, int, int]] = {}
    for i in range(num_entries):
        pos = ifd_off + 2 + i * 12
        tag, typ, cnt, val = struct.unpack(endian + 'HHII', tiff_bytes[pos:pos + 12])
        entries[tag] = (typ, cnt, val)
    next_ifd = struct.unpack(endian + 'I', tiff_bytes[ifd_end:ifd_end + 4])[0]

    buf = bytearray(tiff_bytes)

    def _put_bytes_tag(tag_id: int, tiff_type: int, payload: bytes) -> None:
        if tag_id in _TIFF_STRUCTURAL_TAGS:
            return
        if len(buf) % 2:
            buf.append(0)
        if len(payload) <= 4:
            padded = payload.ljust(4, b'\x00')
            val_int = struct.unpack(endian + 'I', padded)[0]
        else:
            val_int = len(buf)
            buf.extend(payload)
        entries[tag_id] = (tiff_type, len(payload), val_int)

    exif_embedded = False
    xmp_embedded = False
    iptc_embedded = False

    if exif_bytes:
        ascii_tags = _extract_exif_ascii_tags(exif_bytes)
        for tag_id, encoded in ascii_tags.items():
            _put_bytes_tag(tag_id, 2, encoded)
            exif_embedded = True
        subifd_offsets = _relocate_exif_subifds(exif_bytes, buf, endian)
        for sub_tag, sub_off in subifd_offsets.items():
            entries[sub_tag] = (4, 1, sub_off)
            exif_embedded = True

    if xmp_bytes:
        _put_bytes_tag(700, 1, xmp_bytes)
        xmp_embedded = True

    if iptc_bytes:
        _put_bytes_tag(33723, 7, iptc_bytes)
        iptc_embedded = True

    if icc_profile:
        _put_bytes_tag(34675, 7, icc_profile)

    if not (exif_embedded or xmp_embedded or iptc_embedded or icc_profile):
        return tiff_bytes, False, False, False

    if len(buf) % 2:
        buf.append(0)
    new_ifd_off = len(buf)
    sorted_tags = sorted(entries.items())
    buf.extend(struct.pack(endian + 'H', len(sorted_tags)))
    for tag, (typ, cnt, val) in sorted_tags:
        buf.extend(struct.pack(endian + 'HHII', tag, typ, cnt, val))
    buf.extend(struct.pack(endian + 'I', next_ifd))
    buf[4:8] = struct.pack(endian + 'I', new_ifd_off)
    return bytes(buf), exif_embedded, xmp_embedded, iptc_embedded


def _wrap_iptc_for_jpeg_app13(iptc_bytes: bytes) -> bytes:
    """Wrap raw IPTC-IIM bytes in Photoshop 3.0 8BIM APP13 header if needed."""
    if iptc_bytes.startswith(_PHOTOSHOP_PREFIX):
        return iptc_bytes
    pad = b'\x00' if len(iptc_bytes) % 2 else b''
    return (
        _PHOTOSHOP_PREFIX
        + b'8BIM'
        + struct.pack('>HH', 0x0404, 0)
        + struct.pack('>I', len(iptc_bytes))
        + iptc_bytes
        + pad
    )


def inject_jpeg_iptc(jpeg_bytes: bytes, iptc_bytes: bytes | None) -> tuple[bytes, bool]:
    """Insert an APP13 (0xFFED) IPTC segment right after JPEG SOI."""
    if not iptc_bytes or not jpeg_bytes.startswith(b'\xff\xd8'):
        return jpeg_bytes, False
    payload = _wrap_iptc_for_jpeg_app13(iptc_bytes)
    if len(payload) + 2 > 0xFFFF:
        log.warning('IPTC payload exceeds JPEG 64KB segment limit; skipping APP13 embed')
        return jpeg_bytes, False
    segment = b'\xff\xed' + struct.pack('>H', len(payload) + 2) + payload
    return jpeg_bytes[:2] + segment + jpeg_bytes[2:], True


# ----------------------------------------------------------- archival encoder


def _encode_lossless_raster(
    img_bgr: np.ndarray,
    ext: str,
    format_name: str,
    bit_depth: int,
    metadata: MetadataPacket,
    xmp_bytes: bytes | None,
) -> EncodedImage:
    """Encode 8-bit or 16-bit lossless PNG/TIFF with embedded EXIF/XMP/IPTC."""
    is_png = format_name == 'PNG'
    if bit_depth == 16:
        arr16 = promote_to_16bit(img_bgr)
        cv_ext = '.png' if is_png else '.tiff'
        cv_params = [cv2.IMWRITE_PNG_COMPRESSION, 6] if is_png else []
        ok, buf = cv2.imencode(cv_ext, arr16, cv_params)
        if not ok:
            raise ValueError(f'16-bit {format_name} encoding failed')
        raw = buf.tobytes()
        if is_png:
            data, exif_ok, xmp_ok = inject_png_metadata(
                raw,
                exif_bytes=metadata.exif,
                xmp_bytes=xmp_bytes,
                icc_profile=metadata.icc_profile,
            )
            iptc_ok = False
            codec = 'opencv+png-chunks'
        else:
            data, exif_ok, xmp_ok, iptc_ok = inject_tiff_metadata(
                raw,
                exif_bytes=metadata.exif,
                xmp_bytes=xmp_bytes,
                iptc_bytes=metadata.iptc,
                icc_profile=metadata.icc_profile,
            )
            codec = 'opencv+tiff-ifd'
        return EncodedImage(
            data=data,
            ext=ext,
            format_name=format_name,
            bit_depth=16,
            xmp_embedded=xmp_ok,
            xmp_bytes=xmp_bytes,
            exif_embedded=exif_ok,
            iptc_embedded=iptc_ok,
            codec=codec,
        )

    arr8 = normalize_to_8bit(img_bgr)
    im = Image.fromarray(cv2.cvtColor(arr8, cv2.COLOR_BGR2RGB))
    params: dict = {}
    exif_ok = False
    xmp_ok = False
    iptc_ok = False
    if metadata.exif:
        params['exif'] = metadata.exif
        exif_ok = True
    if metadata.icc_profile:
        params['icc_profile'] = metadata.icc_profile
    if is_png:
        pnginfo = PngImagePlugin.PngInfo()
        if xmp_bytes:
            pnginfo.add_itxt('XML:com.adobe.xmp', xmp_bytes.decode('utf-8', errors='replace'))
            xmp_ok = True
        params['pnginfo'] = pnginfo
    else:
        params['compression'] = 'tiff_adobe_deflate'

    out = io.BytesIO()
    im.save(out, format=format_name, **params)
    data = out.getvalue()
    if not is_png and (xmp_bytes or metadata.iptc):
        data, _, xmp_ok, iptc_ok = inject_tiff_metadata(
            data,
            xmp_bytes=xmp_bytes,
            iptc_bytes=metadata.iptc,
        )
    return EncodedImage(
        data=data,
        ext=ext,
        format_name=format_name,
        bit_depth=8,
        xmp_embedded=xmp_ok,
        xmp_bytes=xmp_bytes,
        exif_embedded=exif_ok,
        iptc_embedded=iptc_ok,
        codec='pillow' if is_png else 'pillow+tiff-ifd',
    )


def _encode_jpeg(
    img_bgr: np.ndarray,
    ext: str,
    bit_depth: int,
    metadata: MetadataPacket,
    xmp_bytes: bytes | None,
) -> EncodedImage:
    warnings_list: list[str] = []
    if bit_depth == 16:
        warnings_list.append('JPEG supports 8-bit only; quantized output from 16-bit to 8-bit')
    arr8 = normalize_to_8bit(img_bgr)
    has_meta = bool(metadata.exif or xmp_bytes or metadata.iptc or metadata.icc_profile)
    if has_meta:
        try:
            rgb = cv2.cvtColor(arr8, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            params: dict = {'quality': 95, 'subsampling': 1}
            exif_ok = False
            xmp_ok = False
            if metadata.exif:
                params['exif'] = metadata.exif
                exif_ok = True
            if xmp_bytes:
                params['xmp'] = xmp_bytes
                xmp_ok = True
            if metadata.icc_profile:
                params['icc_profile'] = metadata.icc_profile
            out = io.BytesIO()
            im.save(out, format='JPEG', **params)
            data = out.getvalue()
            data, iptc_ok = inject_jpeg_iptc(data, metadata.iptc)
            return EncodedImage(
                data=data,
                ext=ext,
                format_name='JPEG',
                bit_depth=8,
                xmp_embedded=xmp_ok,
                xmp_bytes=xmp_bytes,
                exif_embedded=exif_ok,
                iptc_embedded=iptc_ok,
                codec='pillow',
                warnings=warnings_list,
            )
        except _PIL_READ_ERRORS as err:
            log.warning('metadata-preserving JPEG encode failed (%s); falling back to OpenCV', err)
            warnings_list.append(f'JPEG metadata embed fallback: {err}')

    ok, buf = cv2.imencode('.jpg', arr8, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f'encoding failed for {ext}')
    return EncodedImage(
        data=buf.tobytes(),
        ext=ext,
        format_name='JPEG',
        bit_depth=8,
        xmp_embedded=False,
        xmp_bytes=xmp_bytes,
        exif_embedded=False,
        iptc_embedded=False,
        codec='opencv',
        warnings=warnings_list,
    )


def _encode_optional_pillow_codec(
    img_bgr: np.ndarray,
    ext: str,
    pil_fmt: str,
    plugin_hint: str,
    bit_depth: int,
    metadata: MetadataPacket,
    xmp_bytes: bytes | None,
    fallback_on_missing_codec: bool,
) -> EncodedImage:
    warnings_list: list[str] = []
    if not codec_available(ext):
        msg = (
            f'{pil_fmt} codec is not available in this environment '
            f'(install {plugin_hint} to enable {pil_fmt} archival output)'
        )
        if not fallback_on_missing_codec:
            raise CodecUnavailableError(msg)
        log.warning('%s; falling back to lossless PNG', msg)
        fallback = _encode_lossless_raster(img_bgr, '.png', 'PNG', bit_depth, metadata, xmp_bytes)
        fallback.warnings.insert(0, f'{msg}; fell back to {bit_depth}-bit PNG')
        return fallback

    if bit_depth == 16:
        warnings_list.append(
            f'{pil_fmt} Pillow encoder uses 8-bit RGB input; quantized output to 8-bit'
        )
    arr8 = normalize_to_8bit(img_bgr)
    rgb = cv2.cvtColor(arr8, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)

    base_params: dict = {'quality': 95}
    if pil_fmt == 'JXL':
        base_params['lossless'] = True
    if metadata.icc_profile:
        base_params['icc_profile'] = metadata.icc_profile

    exif_ok = False
    xmp_ok = False
    params = dict(base_params)
    if metadata.exif:
        params['exif'] = metadata.exif
        exif_ok = True
    if xmp_bytes:
        params['xmp'] = xmp_bytes
        xmp_ok = True

    out = io.BytesIO()
    try:
        im.save(out, format=pil_fmt, **params)
    except TypeError:
        # Some optional plugins accept exif/icc_profile but not xmp keyword arg
        out = io.BytesIO()
        params.pop('xmp', None)
        xmp_ok = False
        try:
            im.save(out, format=pil_fmt, **params)
        except TypeError:
            out = io.BytesIO()
            params.pop('exif', None)
            exif_ok = False
            im.save(out, format=pil_fmt, **base_params)

    return EncodedImage(
        data=out.getvalue(),
        ext=ext,
        format_name=pil_fmt,
        bit_depth=8,
        xmp_embedded=xmp_ok,
        xmp_bytes=xmp_bytes,
        exif_embedded=exif_ok,
        iptc_embedded=False,
        codec=f'pillow-{pil_fmt.lower()}',
        warnings=warnings_list,
    )


def encode_archival_image(
    img_bgr: np.ndarray,
    ext: str,
    *,
    bit_depth: int = 8,
    metadata: MetadataPacket | None = None,
    provenance: dict | None = None,
    preserve_xmp: bool = True,
    fallback_on_missing_codec: bool = False,
) -> EncodedImage:
    """Encode an image with lossless EXIF/XMP/IPTC metadata and optional 16-bit depth."""
    if bit_depth not in (8, 16):
        raise ValueError(f'bit_depth must be 8 or 16, got {bit_depth}')

    norm_ext = ext.lower()
    if not norm_ext.startswith('.'):
        norm_ext = FORMAT_TO_EXT.get(norm_ext, '.' + norm_ext)

    pkt = metadata or MetadataPacket()
    xmp_bytes = (
        build_provenance_xmp(pkt.xmp, provenance)
        if preserve_xmp
        else None
    )

    if norm_ext in ('.jpg', '.jpeg'):
        return _encode_jpeg(img_bgr, norm_ext, bit_depth, pkt, xmp_bytes)
    if norm_ext == '.png':
        return _encode_lossless_raster(img_bgr, '.png', 'PNG', bit_depth, pkt, xmp_bytes)
    if norm_ext in ('.tif', '.tiff'):
        return _encode_lossless_raster(img_bgr, norm_ext, 'TIFF', bit_depth, pkt, xmp_bytes)
    if norm_ext == '.avif':
        return _encode_optional_pillow_codec(
            img_bgr,
            norm_ext,
            'AVIF',
            'pillow-avif-plugin or Pillow>=11.3 with libavif',
            bit_depth,
            pkt,
            xmp_bytes,
            fallback_on_missing_codec,
        )
    if norm_ext == '.jxl':
        return _encode_optional_pillow_codec(
            img_bgr,
            norm_ext,
            'JXL',
            'pillow-jxl-plugin',
            bit_depth,
            pkt,
            xmp_bytes,
            fallback_on_missing_codec,
        )

    # Generic container fallback (e.g., .bmp, .webp): OpenCV encode + sidecar XMP
    arr8 = normalize_to_8bit(img_bgr)
    ok, buf = cv2.imencode(norm_ext, arr8)
    if not ok:
        raise ValueError(f'encoding failed for {norm_ext}')
    return EncodedImage(
        data=buf.tobytes(),
        ext=norm_ext,
        format_name=EXT_TO_PIL_FORMAT.get(norm_ext, norm_ext.lstrip('.').upper()),
        bit_depth=8,
        xmp_embedded=False,
        xmp_bytes=xmp_bytes,
        exif_embedded=False,
        iptc_embedded=False,
        codec='opencv',
    )


def save_archival_image(
    out_path: Path | str,
    img_bgr: np.ndarray,
    *,
    bit_depth: int = 8,
    metadata: MetadataPacket | None = None,
    provenance: dict | None = None,
    preserve_xmp: bool = True,
    fallback_on_missing_codec: bool = False,
    always_write_sidecar: bool = False,
) -> tuple[Path, EncodedImage, Path | None]:
    """Encode and save an archival image, writing a `.xmp` sidecar if needed."""
    target = Path(out_path)
    encoded = encode_archival_image(
        img_bgr,
        target.suffix or '.png',
        bit_depth=bit_depth,
        metadata=metadata,
        provenance=provenance,
        preserve_xmp=preserve_xmp,
        fallback_on_missing_codec=fallback_on_missing_codec,
    )
    final_path = target.with_suffix(encoded.ext)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_bytes(encoded.data)

    xmp_path = None
    if encoded.xmp_bytes and (always_write_sidecar or not encoded.xmp_embedded):
        xmp_path = write_xmp_sidecar(final_path, encoded.xmp_bytes)
    return final_path, encoded, xmp_path
