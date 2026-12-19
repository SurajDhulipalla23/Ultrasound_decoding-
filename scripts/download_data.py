"""Fetch the Caltech archives, check their size and checksum, and unpack them.

    python scripts/download_data.py --dataset bmi2023 --list            # show what is inside
    python scripts/download_data.py --dataset bmi2023 --metadata-only   # session record + docs
    python scripts/download_data.py --dataset bmi2023 --only S3_R1 --yes  # one session
    python scripts/download_data.py --dataset bmi2023 --yes             # the full 34 GB
    python scripts/download_data.py --dataset bmi2023 --yes --archive   # as one zip, md5 checked

By default each file is streamed out of the remote zip and checked against the
CRC recorded in the archive, so the 34 GB zip never has to sit on disk next to
its unpacked copy and an interrupted run picks up at the next file.

Sizes and checksums below were read from the CaltechDATA records on 2026-12-18.
Downloads resume if interrupted. Nothing downloaded here belongs in git: `data/`
is ignored, and two of the three datasets are licensed for non-commercial use.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

DATASETS = {
    "bmi2023": {
        "record": "pa710-cdn95", "file": "fUS_BMI_Data.zip", "size": 34253258547,
        "md5": "6d07baffa0158c9fa9bd57c9c3d5aded", "licence": "CC BY-NC 4.0",
    },
    "lip2025": {
        "record": "p5jan-02r60", "file": "data_NC.zip", "size": 56527114780,
        "md5": "160d998bca377b9962c2e05952a79b55", "licence": "CC0 1.0",
    },
    "human2024": {
        "record": "f3y3k-em558", "file": "data.zip", "size": 957555899,
        "md5": "d5e9f01bc7eedcac55ace4da2ca6a77a", "licence": "CC BY-NC 4.0",
    },
}
AGENT = {"User-Agent": "fus-xsession-downloader"}


def url_of(name: str) -> str:
    d = DATASETS[name]
    return f"https://data.caltech.edu/records/{d['record']}/files/{d['file']}?download=1"


def fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def remote_entries(url: str, size: int) -> list[dict]:
    """Read a remote zip's table of contents with a few small range requests."""
    tail = fetch_range(url, size - 70000, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("zip end-of-directory record not found")
    _, _, _, _, total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i : i + 22])
    if 0xFFFFFFFF in (cd_off, cd_size) or total == 0xFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x06")
        *_, total, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", tail[j : j + 56])
    cd = fetch_range(url, cd_off, cd_off + cd_size - 1)
    entries, p = [], 0
    while cd[p : p + 4] == b"PK\x01\x02":
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p : p + 46])
        method, crc, csize, usize, nlen, elen, clen, off = (
            fields[4], fields[7], fields[8], fields[9], fields[10], fields[11], fields[12],
            fields[16])
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        extra, q = cd[p + 46 + nlen : p + 46 + nlen + elen], 0
        while q + 4 <= len(extra):
            head, length = struct.unpack("<HH", extra[q : q + 4])
            if head == 1:  # zip64 sizes, present only for fields that overflowed
                vals, k = extra[q + 4 : q + 4 + length], 0
                if usize == 0xFFFFFFFF:
                    usize, k = struct.unpack("<Q", vals[k : k + 8])[0], k + 8
                if csize == 0xFFFFFFFF:
                    csize, k = struct.unpack("<Q", vals[k : k + 8])[0], k + 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[k : k + 8])[0]
            q += 4 + length
        entries.append({"name": name, "size": usize, "csize": csize, "offset": off,
                        "method": method, "crc": crc})
        p += 46 + nlen + elen + clen
    return entries


def fetch_member(url: str, entry: dict, dest: Path) -> None:
    header = fetch_range(url, entry["offset"], entry["offset"] + 29)
    nlen, elen = struct.unpack("<HH", header[26:30])
    start = entry["offset"] + 30 + nlen + elen
    raw = fetch_range(url, start, start + entry["csize"] - 1)
    data = raw if entry["method"] == 0 else zlib.decompress(raw, -15)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def stream_member(url: str, entry: dict, dest: Path) -> None:
    """Download one file from inside the remote zip straight to disk and check its CRC.

    This avoids holding the whole archive and its unpacked copy at the same time.
    An already complete file is verified and kept; a partial one is restarted.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == entry["size"]:
        crc = 0
        with open(dest, "rb") as f:
            while chunk := f.read(1 << 22):
                crc = zlib.crc32(chunk, crc)
        if crc == entry["crc"]:
            print(f"{dest.name}: already downloaded")
            return
    header = fetch_range(url, entry["offset"], entry["offset"] + 29)
    nlen, elen = struct.unpack("<HH", header[26:30])
    start = entry["offset"] + 30 + nlen + elen
    req = urllib.request.Request(
        url, headers={**AGENT, "Range": f"bytes={start}-{start + entry['csize'] - 1}"})
    inflate = None if entry["method"] == 0 else zlib.decompressobj(-15)
    crc, done = 0, 0
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(partial, "wb") as f:
        while chunk := r.read(1 << 22):
            done += len(chunk)
            data = chunk if inflate is None else inflate.decompress(chunk)
            crc = zlib.crc32(data, crc)
            f.write(data)
            print(f"\r{dest.name}: {done / 1e9:5.2f} / {entry['csize'] / 1e9:.2f} GB", end="",
                  flush=True)
        if inflate is not None:
            tail = inflate.flush()
            crc = zlib.crc32(tail, crc)
            f.write(tail)
    print()
    if partial.stat().st_size != entry["size"] or crc != entry["crc"]:
        raise ValueError(f"{dest.name}: size or CRC mismatch, run again to retry")
    partial.replace(dest)


def download(name: str, dest: Path) -> Path:
    info = DATASETS[name]
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / info["file"]
    have = target.stat().st_size if target.exists() else 0
    if have > info["size"]:
        raise ValueError(f"{target} is larger than the published file; delete it and retry")
    if have < info["size"]:
        free = shutil.disk_usage(dest).free
        if free < 2.2 * (info["size"] - have):  # the archive plus its unpacked contents
            raise OSError(f"not enough free space in {dest}: {free / 1e9:.0f} GB free")
        req = urllib.request.Request(url_of(name), headers={**AGENT, "Range": f"bytes={have}-"})
        with urllib.request.urlopen(req, timeout=180) as r, open(target, "ab") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
                have += len(chunk)
                print(f"\r{name}: {have / 1e9:6.2f} / {info['size'] / 1e9:.2f} GB", end="",
                      flush=True)
        print()
    if target.stat().st_size != info["size"]:
        raise ValueError(f"{target}: size {target.stat().st_size} != expected {info['size']}")
    digest = hashlib.md5()
    with open(target, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    if digest.hexdigest() != info["md5"]:
        raise ValueError(f"{target}: checksum mismatch, delete it and download again")
    print(f"{name}: size and checksum verified")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, choices=[*DATASETS, "all"])
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--list", action="store_true", help="list archive contents and exit")
    parser.add_argument("--metadata-only", action="store_true",
                        help="fetch only the small JSON and PDF files inside the archive")
    parser.add_argument("--yes", action="store_true", help="do not ask before a large download")
    parser.add_argument("--only", nargs="*", metavar="TEXT",
                        help="fetch only files whose name contains one of these, e.g. S3_R1")
    parser.add_argument("--archive", action="store_true",
                        help="download the whole zip and verify its md5, then unpack")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    names = [n for n in DATASETS if n != "human2024"] if args.dataset == "all" else [args.dataset]
    for name in names:
        info, dest = DATASETS[name], Path(args.dest) / name
        if args.list or args.metadata_only:
            for entry in remote_entries(url_of(name), info["size"]):
                small = entry["name"].lower().endswith((".json", ".pdf", ".txt", ".md"))
                if args.list:
                    print(f"{entry['size']:>14,d}  {entry['name']}")
                elif small and entry["size"] > 0:
                    fetch_member(url_of(name), entry, dest / entry["name"])
                    print(f"wrote {dest / entry['name']}")
            continue
        print(f"{name}: {info['file']}, {info['size'] / 1e9:.1f} GB, licence {info['licence']}")
        if not args.yes and input("download and unpack? [y/N] ").strip().lower() != "y":
            sys.exit("stopped")
        if args.archive:
            archive = download(name, dest)
            with zipfile.ZipFile(archive) as z:
                z.extractall(dest)
            if not args.keep_zip:
                archive.unlink()
            print(f"{name}: unpacked to {dest}")
            continue
        entries = [e for e in remote_entries(url_of(name), info["size"]) if e["size"] > 0]
        if args.only:
            entries = [e for e in entries
                       if e["size"] < 1e6 or any(t in e["name"] for t in args.only)]
        need = sum(e["size"] for e in entries)
        if shutil.disk_usage(dest.parent if dest.parent.exists() else Path.cwd()).free < 1.1 * need:
            sys.exit(f"not enough free disk space for {need / 1e9:.1f} GB")
        print(f"{name}: fetching {len(entries)} files, {need / 1e9:.1f} GB")
        for entry in entries:
            stream_member(url_of(name), entry, dest / entry["name"])
        print(f"{name}: done, files are under {dest}")


if __name__ == "__main__":
    main()
