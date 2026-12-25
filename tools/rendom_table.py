"""Single-file, zero-dependency writer (and header reader) for RENDOM binary tables (.rtab).

Schema: ``rendom.table/2`` (magic ``RNDMTABL``, 16-byte aligned little-endian columns,
header SHA-256 and per-column SHA-256).

Uses only the Python standard library. If NumPy is already installed and a column is a
NumPy array, it uses ``np.ascontiguousarray(...).tobytes()`` as a fast path; plain Python
lists/tuples work identically with zero installed packages.

Drop-in generator usage::

    from rendom_table import write_table

    entry = write_table(
        film_dir,
        "beat12_stone",
        {
            "id": ("u32", ids),
            "rest_place": ("vec3", places),
            "full_size": ("vec3", sizes),
            "rest_turn": ("turn", turns),
        },
        parameters={"beat": "beat12", "object": "stone"},
        script="kit.py",
    )
    # -> {"file": "tables/beat12_stone.<digest8>.rtab", "digest": "<sha256>"}
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import struct
import sys
from typing import Any, Mapping, Sequence

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional fast path
    _np = None

MAGIC = b"RNDMTABL"
SCHEMA = "rendom.table/2"
EXT = "rtab"
HEADER_START = 48
ALIGN = 16

_KINDS: dict[str, tuple[str, int, str]] = {
    # kind: (array.array typecode, components per row, numpy little-endian dtype)
    "u32": ("I", 1, "<u4"),
    "i32": ("i", 1, "<i4"),
    "f32": ("f", 1, "<f4"),
    "vec3": ("f", 3, "<f4"),
    "vec4": ("f", 4, "<f4"),
    "turn": ("f", 4, "<f4"),
}


def _align16(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def _canonical_maker(
    script: str,
    parameters: Mapping[str, Any] | None = None,
    maker_digest: str | None = None,
) -> dict[str, Any]:
    if not isinstance(script, str) or not script.strip():
        raise ValueError("table maker 'script' must be a non-empty string")
    params = dict(parameters) if parameters is not None else {}
    if maker_digest is None:
        raw = json.dumps(
            {"script": script, "parameters": params},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        maker_digest = hashlib.sha256(raw).hexdigest()
    return {
        "script": script,
        "parameters": params,
        "digest": maker_digest,
    }


def _pack_column(name: str, kind: str, values: Any) -> tuple[int, bytes]:
    if kind not in _KINDS:
        raise ValueError(
            f"column {name!r}: unknown kind {kind!r}; expected one of {', '.join(_KINDS)}"
        )
    typecode, width, np_dtype = _KINDS[kind]

    # Fast path when NumPy is available and `values` is a NumPy ndarray.
    if _np is not None and isinstance(values, _np.ndarray):
        if width == 1:
            if values.ndim != 1:
                raise ValueError(f"column {name!r} ({kind}) must be 1D, got shape {values.shape}")
            rows = int(values.shape[0])
        else:
            if values.ndim != 2 or values.shape[1] != width:
                raise ValueError(
                    f"column {name!r} ({kind}) must have shape (N, {width}), got {values.shape}"
                )
            rows = int(values.shape[0])
        arr = _np.ascontiguousarray(values, dtype=_np.dtype(np_dtype))
        if typecode == "f" and rows > 0 and not _np.isfinite(arr).all():
            raise ValueError(f"column {name!r} ({kind}) contains NaN or Inf")
        return rows, arr.tobytes()

    # Pure Python stdlib path (zero external packages).
    seq: Sequence[Any] = values if isinstance(values, Sequence) else list(values)
    rows = len(seq)
    if width == 1:
        if typecode == "f":
            floats = [float(x) for x in seq]
            if not all(math.isfinite(x) for x in floats):
                raise ValueError(f"column {name!r} ({kind}) contains NaN or Inf")
            buf = array.array("f", floats)
        elif typecode == "I":
            buf = array.array("I", (int(x) for x in seq))
        else:
            buf = array.array("i", (int(x) for x in seq))
    else:
        flat: list[float] = []
        for idx, row in enumerate(seq):
            if len(row) != width:
                raise ValueError(
                    f"column {name!r} ({kind}) row {idx} has {len(row)} values, expected {width}"
                )
            for x in row:
                fx = float(x)
                if not math.isfinite(fx):
                    raise ValueError(f"column {name!r} ({kind}) row {idx} contains NaN or Inf")
                flat.append(fx)
        buf = array.array("f", flat)

    if buf.itemsize != 4:  # pragma: no cover - defensive for exotic platforms
        fmt = f"<{len(buf)}{typecode.upper() if typecode == 'I' else typecode}"
        return rows, struct.pack(fmt, *buf)
    if sys.byteorder != "little":
        buf.byteswap()
    return rows, buf.tobytes()


def encode_rtab(
    columns: Mapping[str, tuple[str, Any]],
    *,
    script: str = "generator.py",
    parameters: Mapping[str, Any] | None = None,
    maker_digest: str | None = None,
) -> bytes:
    """Encode ``columns`` (``name -> (kind, values)``) into canonical ``.rtab`` bytes."""
    maker = _canonical_maker(script, parameters, maker_digest)
    col_infos: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    rows: int | None = None

    for name in sorted(columns):
        kind, values = columns[name]
        col_rows, raw = _pack_column(name, kind, values)
        if rows is None:
            rows = col_rows
        elif col_rows != rows:
            raise ValueError(
                f"column {name!r} has {col_rows} rows, other columns have {rows}"
            )
        pad = _align16(offset) - offset
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        col_infos.append(
            {
                "name": name,
                "kind": kind,
                "offset": offset,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        chunks.append(raw)
        offset += len(raw)

    header = {
        "schema": SCHEMA,
        "maker": maker,
        "rows": 0 if rows is None else rows,
        "columns": col_infos,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_digest = hashlib.sha256(hdr_bytes).digest()
    prefix = MAGIC + struct.pack("<Q", len(hdr_bytes)) + hdr_digest + hdr_bytes
    pad = _align16(len(prefix)) - len(prefix)
    return prefix + (b"\x00" * pad) + b"".join(chunks)


def _write_atomic(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    base = os.path.basename(path)
    tmp = os.path.join(parent, f".{base}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def write_rtab(
    path: str,
    columns: Mapping[str, tuple[str, Any]],
    *,
    script: str = "generator.py",
    parameters: Mapping[str, Any] | None = None,
    maker_digest: str | None = None,
) -> str:
    """Atomically write a ``.rtab`` file to ``path`` and return its SHA-256 hex digest."""
    data = encode_rtab(
        columns,
        script=script,
        parameters=parameters,
        maker_digest=maker_digest,
    )
    digest = hashlib.sha256(data).hexdigest()
    _write_atomic(path, data)
    return digest


def write_table(
    film_dir: str,
    name: str,
    columns: Mapping[str, tuple[str, Any]],
    parameters: Mapping[str, Any] | None = None,
    *,
    script: str = "kit.py",
    subdir: str = "tables",
) -> dict[str, str]:
    """Write ``<film_dir>/<subdir>/<name>.<digest8>.rtab`` and return the scene table entry.

    Drop-in replacement for JSON ``write_table(path_dir, name, cols, meta)``:
    returns ``{"file": "tables/<name>.<digest8>.rtab", "digest": "<sha256>"}``.
    """
    data = encode_rtab(columns, script=script, parameters=parameters)
    digest = hashlib.sha256(data).hexdigest()
    filename = f"{name}.{digest[:8]}.{EXT}"
    out_dir = os.path.join(film_dir, subdir)
    out_path = os.path.join(out_dir, filename)
    _write_atomic(out_path, data)
    rel = f"{subdir}/{filename}" if subdir else filename
    return {"file": rel, "digest": digest}


def read_rtab_header(source: str | bytes) -> dict[str, Any]:
    """Verify prefix + header SHA-256 and return the decoded header dict."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        with open(source, "rb") as fh:
            data = fh.read()
    if len(data) < HEADER_START or data[:8] != MAGIC:
        raise ValueError("not a valid RENDOM .rtab file")
    (hdr_len,) = struct.unpack_from("<Q", data, 8)
    hdr_end = HEADER_START + hdr_len
    if hdr_len == 0 or hdr_end > len(data):
        raise ValueError("truncated .rtab header")
    hdr_bytes = data[HEADER_START:hdr_end]
    if hashlib.sha256(hdr_bytes).digest() != data[16:48]:
        raise ValueError(".rtab header SHA-256 mismatch")
    header = json.loads(hdr_bytes.decode("utf-8"))
    if header.get("schema") != SCHEMA:
        raise ValueError(f"unsupported .rtab schema {header.get('schema')!r}")
    return header
