"""Smoke and load test of the hosted upload feature (upload_features_PRD phase 6,
§9.3, UP-NFR2). Run it from YOUR terminal: it needs the passphrase.

    read -r -s -p "Passphrase: " P; echo
    MAGNIPREP_SMOKE_PASSPHRASE="$P" .venv/bin/python plan/smoke_upload_fly.py; unset P

What it does, against https://magnisynth-review.fly.dev by default:
  1. signed out: the sign-in page loads and the upload routes answer 401;
  2. signs in as guest "smoke-test", creates the object "zz smoke test <time>",
     uploads a 5x overview and a 10x image, and checks the object page lists
     them as awaiting analysis, with a thumbnail;
  3. --big-mb N (default 50; capped at the 50-megapixel limit, ~47.6 MB): uploads one N-MB
     image throttled to --rate-kib KiB/s (default 256), to check that Fly's
     proxy keeps a slow upload open;
  4. --load N (default 6): N parallel full-resolution views of the largest
     existing images, the memory-heavy path (afterwards, check the machine
     did not restart: flyctl machine status / flyctl logs);
  5. deletes the test object (it stays in the trash for 30 days; the owner
     can remove it sooner over SSH: rm -r "/data/trash/<entry>").
Exits non-zero on the first failed check. Standard library only.
"""
import argparse
import http.client
import io
import json
import os
import struct
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from getpass import getpass

MAX_SIDE = int(50_000_000 ** 0.5)  # UploadConfig.max_upload_pixels


def bmp(width: int, height: int, seed: int) -> bytes:
    """An 8-bit grayscale BMP with a diagonal ramp (the app accepts only 8-bit images)."""
    row = (width + 3) & ~3
    palette = b"".join(bytes((i, i, i, 0)) for i in range(256))
    offset = 14 + 40 + len(palette)
    header = b"BM" + struct.pack("<IHHI", offset + row * height, 0, 0, offset)
    info = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 8, 0, row * height, 2835, 2835, 256, 0)
    ramp = bytes(range(256)) * ((row + 512) // 256)
    pixels = b"".join(ramp[(y + seed) % 256:(y + seed) % 256 + row] for y in range(height))
    return header + info + palette + pixels


class Site:
    def __init__(self, base: str, host_header: str | None):
        url = urllib.parse.urlsplit(base)
        self.https, self.netloc = url.scheme == "https", url.netloc
        self.host = host_header or url.netloc
        self.origin = f"https://{self.host}"
        self.cookie = None

    def request(self, method, path, body=None, headers=None, timeout=60, rate=None):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        conn = cls(self.netloc, timeout=timeout)
        h = {"Host": self.host, "Origin": self.origin, **(headers or {})}
        if self.cookie:
            h["Cookie"] = f"magni_session={self.cookie}"
        try:
            if rate is None or body is None:
                conn.request(method, path, body=body, headers=h)
            else:  # throttled streaming upload
                conn.putrequest(method, path, skip_host=True)
                for key, value in {**h, "Content-Length": str(len(body))}.items():
                    conn.putheader(key, value)
                conn.endheaders()
                stream, sent, start = io.BytesIO(body), 0, time.monotonic()
                while data := stream.read(max(1024, rate // 4)):
                    conn.send(data)
                    sent += len(data)
                    ahead = sent / rate - (time.monotonic() - start)
                    if ahead > 0:
                        time.sleep(ahead)
            resp = conn.getresponse()
            return resp.status, resp.headers, resp.read()
        finally:
            conn.close()

    def json(self, method, path, payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        status, headers, raw = self.request(method, path, body, {"Content-Type": "application/json"} if body else None)
        try:
            return status, headers, json.loads(raw) if raw else None
        except ValueError:
            return status, headers, raw[:200]

    def upload(self, obj, level, role, filename, data, rate=None, timeout=60):
        query = urllib.parse.urlencode({"object": obj, "level": level, "role": role, "filename": filename})
        status, _, raw = self.request("POST", f"/api/upload?{query}", data,
                                      {"Content-Type": "application/octet-stream"}, timeout=timeout, rate=rate)
        return status, raw


def view_images(view) -> list[dict]:
    """The object page lists images per level."""
    if not isinstance(view, dict):
        return []
    return [img for level in view.get("levels", []) for img in level.get("images", [])]


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        sys.exit(1)


def load_test(site: Site, count: int) -> None:
    _, _, listing = site.json("GET", "/api/browse")
    objects = [e["name"] for e in (listing or {}).get("entries", []) if not e["name"].startswith("zz smoke")]
    images = []
    for obj in objects:
        status, _, view = site.json("GET", "/api/object?" + urllib.parse.urlencode({"name": obj}))
        if status == 200 and isinstance(view, dict):
            images += [(img.get("size_bytes", 0), obj, img["path"]) for img in view_images(view)]
    biggest = sorted(images, reverse=True)[:count]
    results = []

    def view_full(obj, path):
        start = time.monotonic()
        status, headers, raw = site.request("GET", "/images/raw?" + urllib.parse.urlencode(
            {"object": obj, "path": path, "full": "1"}), timeout=180)
        results.append((status, len(raw), time.monotonic() - start))

    threads = [threading.Thread(target=view_full, args=(obj, path)) for _, obj, path in biggest]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    served = [r for r in results if r[0] == 200]
    deferred = [r for r in results if r[0] == 503]
    slowest = max((r[2] for r in results), default=0)
    print(f"     {len(biggest)} parallel full views of the largest images: {len(served)} served, "
          f"{len(deferred)} told to retry (503), slowest {slowest:.1f} s", flush=True)
    check(bool(served) and len(served) + len(deferred) == len(results), "load: every request served or deferred")
    check(site.request("GET", "/")[0] == 200, "app still answering after the load")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke and load test of the hosted upload feature")
    parser.add_argument("--url", default="https://magnisynth-review.fly.dev")
    parser.add_argument("--host-header", help="for a local container: the hosted name it expects")
    parser.add_argument("--big-mb", type=int, default=50, help="0 skips the throttled upload")
    parser.add_argument("--rate-kib", type=int, default=256)
    parser.add_argument("--load", type=int, default=6, help="0 skips the load test")
    parser.add_argument("--keep", action="store_true", help="do not delete the test object")
    args = parser.parse_args()
    passphrase = os.environ.get("MAGNIPREP_SMOKE_PASSPHRASE") or getpass("Passphrase: ")
    site = Site(args.url, args.host_header)

    check(site.request("GET", "/")[0] == 200, "sign-in page loads")
    for path in ("/api/object/create", "/api/upload?object=x&level=5&role=overview&filename=a.bmp"):
        status = site.request("POST", path, b"{}", {"Content-Type": "application/json"})[0]
        check(status == 401, f"signed out: {path.split('?')[0]} -> 401")

    status, headers, _ = site.json("POST", "/api/login", {"passphrase": passphrase, "name": "smoke-test"})
    cookie = next((c.split(";")[0].split("=", 1)[1] for c in headers.get_all("Set-Cookie") or []
                   if c.startswith("magni_session=")), None)
    check(status == 200 and bool(cookie), "signed in as guest:smoke-test")
    site.cookie = cookie

    name = "zz smoke test " + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    check(site.json("POST", "/api/object/create", {"name": name})[0] == 201, f"created object '{name}'")
    try:
        status, raw = site.upload(name, 5, "overview", "5x.bmp", bmp(1280, 960, 1))
        check(status == 201, f"uploaded the 5x overview ({status} {raw[:100]!r})")
        status, raw = site.upload(name, 10, "image", "10x_1.bmp", bmp(1280, 960, 2))
        check(status == 201, f"uploaded a 10x image ({status} {raw[:100]!r})")
        status, _, view = site.json("GET", "/api/object?" + urllib.parse.urlencode({"name": name}))
        images = view_images(view)
        view = view if isinstance(view, dict) else {}
        check(status == 200 and view.get("state") == "awaiting_analysis" and len(images) == 2,
              f"object page: awaiting analysis with 2 images (state {view.get('state')})")
        thumb = site.request("GET", "/images/raw?" + urllib.parse.urlencode({"object": name, "path": images[0]["path"]}))
        check(thumb[0] == 200 and thumb[1].get("Content-Type", "").startswith("image/"), "thumbnail served")

        if args.big_mb:
            # 8-bit: one byte per pixel, capped just under the app's 50-megapixel limit
            side = min(int((args.big_mb * 1024 * 1024) ** 0.5), MAX_SIDE) & ~3
            data = bmp(side, side, 3)
            seconds = len(data) / (args.rate_kib * 1024)
            print(f"     uploading {len(data) / 2**20:.1f} MB ({side}x{side}) at {args.rate_kib} KiB/s "
                  f"(~{seconds / 60:.1f} min)...", flush=True)
            start = time.monotonic()
            status, raw = site.upload(name, 10, "image", "10x_big.bmp", data, rate=args.rate_kib * 1024,
                                      timeout=max(120, int(seconds * 2)))
            check(status == 201, f"throttled upload finished in {time.monotonic() - start:.0f} s "
                                 f"({status} {raw[:100]!r})")
        if args.load:
            load_test(site, args.load)
    finally:
        if not args.keep:
            status = site.json("POST", "/api/object/delete", {"object": name, "confirm_name": name})[0]
            print(("PASS " if status == 200 else "WARN ") + f"deleted the test object ({status})", flush=True)
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
