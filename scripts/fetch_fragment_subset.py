"""Fetch only the FCGF members needed for a SHOMEI fragment experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from io import RawIOBase
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32

from shomei.fragment_data import BENCHMARKS, fragment_member, pair_records


ARCHIVE_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1kRwuTHlNPr9siENcEMddCO23Oaq0cz-X&export=download&confirm=t"
)
ARCHIVE_SIZE = 2957976902
# Start of the central directory for the specific linked archive.
DIRECTORY_OFFSET = 2957568865


def fetch_range(start, stop):
    byte_range = f"bytes {start}-{stop - 1}/{ARCHIVE_SIZE}"
    for attempt in range(4):
        try:
            request = Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{stop - 1}"})
            with urlopen(request, timeout=25) as response:
                if response.status != 206 or response.headers.get("Content-Range") != byte_range:
                    raise OSError(f"Unexpected response for {byte_range}")
                contents = response.read(stop - start + 1)
            if len(contents) != stop - start:
                raise OSError(f"Incomplete response for {byte_range}")
            return contents
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            sleep(1 + attempt)


class SparseArchive(RawIOBase):
    """Seekable ZIP view over a fetched directory and one optional member."""

    def __init__(self, directory, member=b"", member_offset=0):
        self.regions = ((DIRECTORY_OFFSET, directory), (member_offset, member))
        self.offset = 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        current = (0, self.offset, ARCHIVE_SIZE)[whence]
        self.offset = max(0, current + offset)
        return self.offset

    def read(self, size=-1):
        stop = ARCHIVE_SIZE if size < 0 else min(ARCHIVE_SIZE, self.offset + size)
        for start, contents in self.regions:
            if start <= self.offset <= stop <= start + len(contents):
                result = contents[self.offset - start : stop - start]
                self.offset = stop
                return result
        raise OSError(f"ZIP reader requested unavailable bytes {self.offset}-{stop - 1}")


def fetch_subset(args):
    required = set()
    for _, scene, records in pair_records(args.metadata, args.benchmarks, args.split, args.max_pairs_per_scene, args.seed):
        for header, *_ in records:
            required.update(fragment_member(scene, int(index)) for index in header.split()[:2])
    if not required:
        raise ValueError("No descriptors requested")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = args.output.parent / "sc2-pcr-fcgf-members"
    cache.mkdir(exist_ok=True)
    directory = fetch_range(DIRECTORY_OFFSET, ARCHIVE_SIZE)
    with ZipFile(SparseArchive(directory)) as archive:
        metadata = {info.filename: info for info in archive.infolist()}
    offsets = sorted({info.header_offset for info in metadata.values()} | {DIRECTORY_OFFSET})
    ends = dict(zip(offsets, offsets[1:]))

    def member_path(name):
        _, _, scene, filename = name.split("/")
        return cache / f"{scene}_{filename}"

    def download(name):
        path = member_path(name)
        if path.exists() and crc32(path.read_bytes()) == metadata[name].CRC:
            return
        start = metadata[name].header_offset
        contents = fetch_range(start, ends[start])
        with ZipFile(SparseArchive(directory, contents, start)) as archive:
            data = archive.read(name)  # Verifies original member CRC.
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(path)

    names = sorted(required, key=lambda name: metadata[name].header_offset)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, _ in enumerate(pool.map(download, names), start=1):
            if index % 25 == 0 or index == len(names):
                print(f"{index}/{len(names)} descriptor files ready", flush=True)
    partial = args.output.with_suffix(".part")
    with ZipFile(partial, "w") as archive:
        for name in names:
            archive.write(member_path(name), name)
    partial.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", choices=BENCHMARKS, nargs="+", default=BENCHMARKS)
    parser.add_argument("--split", choices=("dev", "heldout", "all"), default="heldout")
    parser.add_argument("--max-pairs-per-scene", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.max_pairs_per_scene < 0 or args.seed < 0 or args.workers < 1:
        parser.error("require nonnegative pair limit and seed, and at least one worker")
    fetch_subset(args)


if __name__ == "__main__":
    main()
