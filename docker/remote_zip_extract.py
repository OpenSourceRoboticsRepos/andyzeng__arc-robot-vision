#!/usr/bin/env python3
"""Extract selected members of a remote ZIP over HTTP range requests
(replication helper: avoids downloading the 1.6 GB / 0.7 GB / 4.6 GB dataset zips
when only the test split is needed).

usage: remote_zip_extract.py URL OUTDIR (--list | --prefix P [P ...] | --names FILE)
"""
import io, os, struct, sys, zlib, zipfile, urllib.request
import concurrent.futures as cf


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method='HEAD')
        self.size = int(urllib.request.urlopen(req, timeout=60).headers['Content-Length'])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or not len(b):
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})
        d = urllib.request.urlopen(req, timeout=120).read()
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def fetch_member(url, info, out):
    dst = os.path.join(out, info.filename)
    if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
        return None
    err = None
    for _ in range(5):
        try:
            start = info.header_offset
            end = start + 30 + len(info.filename.encode()) + 1024 + info.compress_size
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            d = urllib.request.urlopen(req, timeout=180).read()
            n, m = struct.unpack('<HH', d[26:30])
            raw = d[30 + n + m: 30 + n + m + info.compress_size]
            data = raw if info.compress_type == 0 else zlib.decompress(raw, -15)
            if len(data) != info.file_size:
                raise IOError('size mismatch')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'wb') as f:
                f.write(data)
            return None
        except Exception as e:  # retry
            err = e
    return f'{info.filename}: {err}'


def main():
    url, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 20))
    infos = [i for i in z.infolist() if not i.is_dir()]
    if mode == '--list':
        for i in infos:
            print(i.file_size, i.filename)
        return
    if mode == '--prefix':
        pref = tuple(sys.argv[4:])
        infos = [i for i in infos if i.filename.startswith(pref)]
    else:
        names = {l.strip() for l in open(sys.argv[4]) if l.strip()}
        infos = [i for i in infos if i.filename in names]
    print(f'[fetch] {len(infos)} files, {sum(i.compress_size for i in infos) / 1e6:.1f} MB from {url}', flush=True)
    with cf.ThreadPoolExecutor(16) as ex:
        fails = [r for r in ex.map(lambda i: fetch_member(url, i, out), infos) if r]
    for f in fails:
        print('[fetch] FAILED', f)
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
