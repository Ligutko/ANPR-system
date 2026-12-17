"""List or partly extract a remote zip through HTTP Range requests (public AUTO.RIA datasets).

Usage:
  python -I -X utf8 remote_zip.py list  <url>
  python -I -X utf8 remote_zip.py get   <url> <name-prefix> <out-dir>
The archive content is untrusted data: only file basenames are used, inside <out-dir>.
"""
import collections
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BLOCK = 4 * 1024 * 1024


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
        self.size = int(head.headers["Content-Length"])
        self.blocks = collections.OrderedDict()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i):
        if i not in self.blocks:
            a, b = i * BLOCK, min(self.size, (i + 1) * BLOCK) - 1
            for attempt in range(4):
                try:
                    req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        if r.status != 206:
                            raise OSError("server ignored the Range header")
                        self.blocks[i] = r.read()
                    break
                except Exception:
                    if attempt == 3:
                        raise
            self.fetched += len(self.blocks[i])
            while len(self.blocks) > 16:
                self.blocks.popitem(last=False)
        return self.blocks[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n:
            i, off = divmod(self.pos, BLOCK)
            chunk = self._block(i)[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def main():
    mode, url = sys.argv[1], sys.argv[2]
    f = RangeFile(url)
    z = zipfile.ZipFile(f)
    infos = z.infolist()
    if mode == "list":
        dirs = collections.Counter()
        sizes = collections.Counter()
        for i in infos:
            key = i.filename.rsplit("/", 1)[0] if "/" in i.filename else "."
            dirs[key] += 1
            sizes[key] += i.compress_size
        for k in sorted(dirs):
            print(f"{dirs[k]:8d} files {sizes[k] / 1e6:9.1f} MB  {k}")
        for i in infos:
            if i.filename.lower().endswith((".md", ".txt", "license")) and i.file_size < 100000:
                print("DOC", i.filename)
        print("fetched MB", round(f.fetched / 1e6, 1))
        return
    prefix, out = sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    picked = sorted((i for i in infos if i.filename.startswith(prefix) and not i.is_dir()),
                    key=lambda i: i.header_offset)
    for i in picked:
        (out / Path(i.filename).name).write_bytes(z.read(i))
    print("saved", len(picked), "fetched MB", round(f.fetched / 1e6, 1))


if __name__ == "__main__":
    main()
