"""Read a local or public S3 uncompressed Zarr v2 CT level with full input provenance."""

from pathlib import Path
import os, tempfile
from urllib.parse import urlparse
import hashlib, json, re, subprocess
import numpy as np
from .patch import nearby_keys

S3_HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
S3_BUCKET = "vesuvius-challenge-open-data"


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_bytes(url, limit):
    parts = urlparse(url)
    if (
        parts.scheme != "https"
        or parts.netloc not in [S3_HOST, "dl.ash2txt.org"]
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Expected an official public HTTPS data URL")
    p = subprocess.run(
        [
            "curl",
            "-q",
            "-sS",
            "--proto",
            "=https",
            "--retry",
            "2",
            "--max-time",
            "90",
            "--max-filesize",
            str(limit),
            "-w",
            "%{http_code}",
            url,
        ],
        capture_output=True,
    )
    if p.returncode:
        raise RuntimeError(f"CT request failed at {url} with curl code {p.returncode}")
    status = p.stdout[-3:]
    if status == b"404":
        raise FileNotFoundError(url)
    if status != b"200" or len(p.stdout) - 3 > limit:
        raise RuntimeError(f"Unexpected HTTP response {status!r} at {url}")
    return p.stdout[:-3]


def normalize_s3(name):
    u = urlparse(str(name))
    if (
        (u.scheme, u.netloc) not in [("s3", S3_BUCKET), ("https", S3_HOST)]
        or u.query
        or u.fragment
    ):
        raise ValueError("Use the public Vesuvius Challenge S3 bucket only")
    r = re.fullmatch(
        r"/(PHerc[A-Za-z0-9_-]+)/volumes/([0-9]{14})-([0-9]+(?:\.[0-9]+)?)um-[A-Za-z0-9_.-]+\.zarr/([0-9]{1,2})/?",
        u.path,
    )
    if not r or ".." in u.path:
        raise ValueError("Expected PHerc.../volumes/ID-pitchum-...zarr/LEVEL")
    scroll, uid, pitch, level = r.groups()
    if int(level) > 12:
        raise ValueError("Unexpected CT pyramid level")
    return "https://" + S3_HOST + u.path.rstrip("/") + "/", dict(
        scroll=scroll,
        volume_uuid=uid,
        level=int(level),
        level_voxel_um=round(float(pitch) * 2 ** int(level), 8),
    )


class CTLevel:
    def __init__(self, root, cache=None, limit_mib=256):
        self.log = {}
        self.used = 0
        self.ct_bytes = 0
        self.limit = limit_mib * 1024 * 1024
        self.url = None
        self.identity = {}
        if str(root).startswith(("s3://", "https://")):
            if not cache:
                raise ValueError(
                    "Set --ct-cache to a local cache outside the source and output"
                )
            self.url, self.identity = normalize_s3(root)
            self.folder = (
                Path(cache) / hashlib.sha256(self.url.encode()).hexdigest()[:24]
            )
            if self.folder.is_symlink():
                raise ValueError("Unexpected cache link")
            self.folder.mkdir(parents=True, exist_ok=True)
        else:
            if cache:
                raise ValueError("Use --ct-cache only for remote CT")
            self.folder = Path(root).resolve(strict=True)
        metadata = self._read(".zarray", ".zarray", 65536)
        z = json.loads(metadata)
        if (
            z.get("zarr_format") != 2
            or z.get("chunks") != [128] * 3
            or z.get("dtype") != "|u1"
            or z.get("compressor") is not None
            or z.get("filters") is not None
            or z.get("order") != "C"
        ):
            raise ValueError(
                "Expected an uncompressed uint8 C-order Zarr v2 level with 128³ chunks"
            )
        if len(z["shape"]) != 3 or not all(
            type(i) == int and 0 < i < 2**31 for i in z["shape"]
        ):
            raise ValueError("Invalid CT dimensions")
        self.shape = np.array(z["shape"], int)
        self.sep = z.get("dimension_separator", ".")
        if self.sep not in ["/", "."]:
            raise ValueError("Unexpected separator")

    def _read(self, filename, relative, size):
        path = self.folder / filename
        if not self.url and not path.exists():
            path = self.folder / relative
        if path.is_symlink() or not path.resolve().is_relative_to(
            self.folder.resolve()
        ):
            raise ValueError("Unexpected CT path")
        if not path.exists():
            if (
                not self.url
                or self.limit == 0
                or (relative != ".zarray" and self.ct_bytes + size > self.limit)
            ):
                self.log[relative] = dict(
                    state="download_limit" if self.url else "missing"
                )
                raise FileNotFoundError(relative)
            try:
                b = get_bytes(self.url + relative, size)
            except FileNotFoundError:
                self.log[relative] = dict(state="HTTP 404")
                raise
            if relative != ".zarray" and len(b) != size:
                raise ValueError("Wrong CT chunk length")
            if relative == ".zarray":
                json.loads(b)
            # Link the completed temporary file, preserving any concurrent cache fill.
            with tempfile.NamedTemporaryFile(dir=self.folder) as tmp:
                tmp.write(b)
                tmp.flush()
                try:
                    os.link(tmp.name, path)
                except FileExistsError:
                    if path.is_symlink() or path.read_bytes() != b:
                        raise ValueError("Conflicting CT cache entry")
            self.used += len(b)
            if relative != ".zarray":
                self.ct_bytes += len(b)
        else:
            if path.stat().st_size > size:
                raise ValueError("Oversized CT file")
            b = path.read_bytes()
        if relative != ".zarray" and len(b) != size:
            raise ValueError("Wrong CT chunk length")
        entry = dict(state="read", bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
        prior = self.log.get(relative)
        if prior is not None and prior != entry:
            raise ValueError("CT file changed during processing")
        self.log[relative] = entry
        return b

    def __call__(self, raw, keys=None):
        """Return the CT box around a hole and its XYZ origin."""
        try:
            keys = keys or nearby_keys(raw)
        except ValueError as ex:
            raise FileNotFoundError("Unsupported CT extent") from ex
        lo = np.min(keys, axis=0)
        hi = np.max(keys, axis=0)
        if np.any(lo < 0) or np.any(hi * 128 >= self.shape):
            raise FileNotFoundError("Outside CT grid")
        data = np.empty(tuple(128 * (hi - lo + 1)), np.uint8)
        for k in keys:
            b = self._read(
                "-".join(map(str, k)) + ".raw", self.sep.join(map(str, k)), 128**3
            )
            a, b0, c = (np.array(k) - lo) * 128
            data[a : a + 128, b0 : b0 + 128, c : c + 128] = np.frombuffer(
                b, np.uint8
            ).reshape(128, 128, 128)
        # At the high-volume edge, padded Zarr chunk bytes lie beyond the scan.
        shape = np.minimum(np.array(data.shape), self.shape - lo * 128)
        return data[: shape[0], : shape[1], : shape[2]], lo[::-1] * 128

    def describe(self):
        return dict(
            format="zarr-v2",
            source=self.url or self.folder.name,
            shape_zyx=self.shape.tolist(),
            **self.identity,
            downloaded_bytes=self.used,
            files=self.log,
        )
