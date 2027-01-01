"""Download the GDX model files into models/ (also: gdx download).

  python tools/get_models.py                          # Trailer + Leader
  python tools/get_models.py --only leader            # Leader (and the evictor) only
  python tools/get_models.py --only evictor           # evictor only (learned eviction, --evict)
  python tools/get_models.py --leader-url URL         # Leader from another URL
  python tools/get_models.py --verify                 # also check sha256 against Hugging Face (slow)

Files:
  Trailer  Qwen3-30B-A3B-UD-Q3_K_XL.gguf                       ~13.8 GB, from unsloth/Qwen3-30B-A3B-GGUF
  Leader   GDX-Leader-Qwen3-30B-A3B-Q5_K_M.gguf                 ~0.1 GB, from the GDX Leader repo on Hugging Face
  Evictor  GDX-Evictor-Qwen3-30B-A3B-N8-Q8_0.gpn               ~18 MB, same repo; optional (learned eviction, --evict),
           always checked against its sha256. If it is missing, GDX runs with the default cache eviction.

Downloads go to <name>.part first and are renamed when complete. Run the script again to resume
after a break (HTTP Range). Files that are already complete are skipped.
A Hugging Face token (--hf-token or env HF_TOKEN) is only needed if the repo asks for one.

Python 3 standard library only.
"""
import argparse, hashlib, os, shutil, sys, time, json
import urllib.error, urllib.parse, urllib.request

GDX_CMD = ".\\gdx" if os.name == "nt" else "./gdx"  # how the user types the command in the repo folder
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = "gdx-get-models/1.0"
CHUNK = 1 << 20          # 1 MiB reads
DISK_MARGIN = 512 << 20  # keep 512 MiB free after the downloads
RETRIES = 8

TRAILER = {
    "label": "Trailer",
    "name": "Qwen3-30B-A3B-UD-Q3_K_XL.gguf",
    "repo": "unsloth/Qwen3-30B-A3B-GGUF",
    "size": 13833048640,  # size of the file GDX was measured with
}
# Hugging Face repo of the Leader and the evictor; env GOLDI_LEADER_REPO overrides it.
# The repo was first published as gpuslayer/GDX-Leader-Qwen3-30B-A3B: that id is tried when the new one fails.
LEADER_REPO = os.environ.get("GOLDI_LEADER_REPO", "gpuslayer/GDX-Qwen3-30B-A3B")
LEADER_REPO_OLD = "gpuslayer/GDX-Leader-Qwen3-30B-A3B"


def hf_urls(name):
    """Download URLs of a file in the Leader repo: the current repo id first, then the old one."""
    repos = [LEADER_REPO] + ([LEADER_REPO_OLD] if "GOLDI_LEADER_REPO" not in os.environ else [])
    return [f"https://huggingface.co/{r}/resolve/main/{name}" for r in repos]
LEADER = {
    "label": "Leader",
    "name": "GDX-Leader-Qwen3-30B-A3B-Q5_K_M.gguf",
    "size": 99825056,
}
# evictor for learned eviction (gdx serve --evict): a separate file in the Leader repo, so the Leader file stays the same.
# Optional: when it cannot be downloaded, everything else still works (the cache uses its default eviction).
EVICTOR = {
    "label": "Evictor",
    "name": "GDX-Evictor-Qwen3-30B-A3B-N8-Q8_0.gpn",
    "size": 18973014,
    "sha256": "28c7d5efc9d471bf1a50c613fd7b13d1b6e320aa67c1c72acc9d4759882b37fd",
    "optional": True,
}


EVICTOR_OFF = "learned eviction (--evict) stays off; the cache uses its default eviction (ClassLRU)."


def optional_missing(j, dest):
    """Plan entry for a file the server does not give: None (an error), or for an optional file the local copy
    (checked by its sha256 later) or a note that it is skipped."""
    if not j.get("optional"):
        return None
    if dest.exists():
        print("  using the file that is already here")
        return dict(j, dest=dest, size=None, known=j["size"], sha=None, skip=True, have=0)
    print(f"  {j['label']} not available: {EVICTOR_OFF}")
    return dict(j, missing=True, skip=True)


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises HTTPError with the 3xx headers, which is what we want


def make_request(url, token, headers=None, method=None):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": UA, **(headers or {})})
    host = urllib.parse.urlparse(url).hostname or ""
    if token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        # unredirected: the token is not sent on to the CDN the file is served from
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def explain_http_error(e, url):
    if e.code in (401, 403):
        return (f"HTTP {e.code} for {url}\n"
                "  Access denied. If the repo needs a login, pass --hf-token or set HF_TOKEN\n"
                "  (create a read token at https://huggingface.co/settings/tokens).")
    if e.code == 404:
        return f"HTTP 404 for {url}\n  The file is not there. Check the URL / revision."
    return f"HTTP {e.code} {e.reason} for {url}"


def probe(url, token):
    """Return (size or None, sha256 or None) without downloading the file."""
    size = sha = None
    # 1) Hugging Face answers the resolve URL with a redirect that carries X-Linked-Size / X-Linked-Etag.
    opener = urllib.request.build_opener(_NoRedirect)
    redirected = False
    hdrs = {}
    try:
        with opener.open(make_request(url, token, method="HEAD"), timeout=30) as resp:
            hdrs = resp.headers
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            hdrs, redirected = e.headers, True
        elif e.code in (401, 403, 404):
            raise
        # other errors (e.g. 405 HEAD not allowed): fall through to the Range probe
    linked = hdrs.get("X-Linked-Size", "")
    if linked.isdigit():
        size = int(linked)
    etag = (hdrs.get("X-Linked-Etag") or hdrs.get("ETag") or "").replace("W/", "").strip('"').lower()
    if len(etag) == 64 and all(c in "0123456789abcdef" for c in etag):
        sha = etag
    if size is None and not redirected and hdrs.get("Content-Length", "").isdigit():
        size = int(hdrs["Content-Length"])  # a plain server answered HEAD with the file itself
    # 2) Any server: ask for one byte and read the total from Content-Range.
    if size is None:
        try:
            with urllib.request.urlopen(make_request(url, token, {"Range": "bytes=0-0"}), timeout=30) as r:
                cr = r.headers.get("Content-Range", "")
                if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                    size = int(cr.rsplit("/", 1)[1])
                elif r.status == 200 and r.headers.get("Content-Length", "").isdigit():
                    size = int(r.headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code != 416:
                raise
    return size, sha


class Progress:
    def __init__(self, total, start):
        self.total, self.start_bytes = total, start
        self.t0 = self.last = time.time()
        self.tty = sys.stdout.isatty()
        self.last_pct = -1

    def update(self, done, final=False):
        now = time.time()
        if not final and now - self.last < (0.5 if self.tty else 15):
            return
        self.last = now
        rate = (done - self.start_bytes) / max(now - self.t0, 1e-6)
        if self.total:
            pct = 100.0 * done / self.total
            eta = (self.total - done) / rate if rate > 0 else 0
            msg = (f"  {pct:5.1f}%  {human(done)} / {human(self.total)}  "
                   f"{human(rate)}/s  ETA {int(eta // 60)}m{int(eta % 60):02d}s")
        else:
            msg = f"  {human(done)}  {human(rate)}/s"
        if self.tty:
            sys.stdout.write("\r" + msg.ljust(78))
            if final:
                sys.stdout.write("\n")
        else:
            print(msg)
        sys.stdout.flush()


def download(url, dest, size, token):
    """Download url to dest via dest.part, resuming. Returns True when dest is complete."""
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if size and have == size:
            break
        if size and have > size:
            print(f"  {part.name} is larger than the file on the server; starting over.")
            part.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        if have:
            print(f"  resuming at {human(have)}")
        try:
            with urllib.request.urlopen(make_request(url, token, headers), timeout=60) as r:
                if have and r.status != 206:
                    print("  server ignored the resume request; starting from 0")
                    have = 0
                mode = "ab" if have else "wb"
                prog = Progress(size, have)
                done = have
                with open(part, mode) as f:
                    while True:
                        buf = r.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        prog.update(done)
                prog.update(done, final=True)
            if size is None or done == size:
                break
            print(f"  connection ended early ({human(done)} of {human(size)})")
        except urllib.error.HTTPError as e:
            if e.code == 416 and size and have == size:
                break
            if e.code in (401, 403, 404):
                print("  " + explain_http_error(e, url))
                return False
            print(f"  HTTP {e.code} {e.reason} (try {attempt}/{RETRIES})")
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            print(f"\n  network error: {e} (try {attempt}/{RETRIES})")
        if attempt < RETRIES:
            time.sleep(min(60, 2 ** attempt))
    else:
        print(f"  giving up after {RETRIES} tries; run the script again to resume.")
        return False
    got = part.stat().st_size
    if size and got != size:
        print(f"  incomplete: {human(got)} of {human(size)}; run the script again to resume.")
        return False
    os.replace(part, dest)
    return True

def mark_verified(path, sha):
  notes_file = path.with_name(".verified.json")
  notes = {}
  try:
    notes = json.loads(notes_file.read_text())
  except (OSError, ValueError):
    pass
  st = path.stat()
  notes[path.name] = {"size": st.st_size , "mtime_ns": st.st_mtime_ns , "sha256": sha}
  notes_file.write_text(json.dumps(notes))

def is_verified(path, sha):
  notes_file = path.with_name(".verified.json")
  try:
    notes = json.loads(notes_file.read_text())
  except (OSError, ValueError):
    return False
  st = path.stat()
  return notes.get(path.name) == {"size": st.st_size , "mtime_ns": st.st_mtime_ns , "sha256": sha}
  
def sha256_file(path):
    h = hashlib.sha256()
    total = path.stat().st_size
    prog = Progress(total, 0)
    done = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(8 * CHUNK)
            if not buf:
                break
            h.update(buf)
            done += len(buf)
            prog.update(done)
    prog.update(done, final=True)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(ROOT / "models"), help="where to put the files (default: models/)")
    ap.add_argument("--only", choices=["all", "trailer", "leader", "evictor"], default="all")
    ap.add_argument("--leader-url", default=os.environ.get("GOLDI_LEADER_URL"),
                    help="URL of the Leader GGUF (default: env GOLDI_LEADER_URL)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
                    help="Hugging Face token (default: env HF_TOKEN)")
    ap.add_argument("--revision", default="main",
                    help="branch or commit of the Trailer repo (default: main; a commit hash pins the exact file)")
    ap.add_argument("--verify", action="store_true", help="check sha256 against Hugging Face after download (slow)")
    a = ap.parse_args()

    mdir = Path(a.models_dir)
    mdir.mkdir(parents=True, exist_ok=True)

    jobs = []
    if a.only in ("all", "trailer"):
        url = f"https://huggingface.co/{TRAILER['repo']}/resolve/{a.revision}/{TRAILER['name']}"
        jobs.append(dict(TRAILER, url=url))
    if a.only in ("all", "leader"):
        if a.leader_url:
            jobs.append(dict(LEADER, url=a.leader_url))
        elif not LEADER_REPO.startswith("OWNER/"):
            jobs.append(dict(LEADER, urls=hf_urls(LEADER["name"])))
        else:
            print("Leader: no URL given, skipped.")
            print("  The Leader (draft head) has no public download yet. When you have its URL, run:")
            print("    python tools/get_models.py --only leader --leader-url <URL>")
            print("  or set GOLDI_LEADER_URL. You can also copy the file by hand into")
            print(f"    {mdir / LEADER['name']}")
            print(f"  Without it, run {GDX_CMD} serve --leader none (slower).")
            print()
    if a.only in ("all", "leader", "evictor") and not LEADER_REPO.startswith("OWNER/"):
        jobs.append(dict(EVICTOR, urls=hf_urls(EVICTOR["name"])))

    if not jobs:
        return 0

    # Probe sizes first, so the disk check covers everything before any byte is written.
    plan = []
    for j in jobs:
        dest = mdir / j["name"]
        print(f"{j['label']}: {j['name']}")
        found = None
        for url in j.get("urls") or [j["url"]]:  # the current repo id first, then the old one
            print(f"  from {url}")
            try:
                found = (url,) + probe(url, a.hf_token)
                break
            except urllib.error.HTTPError as e:
                print("  " + explain_http_error(e, url))
            except (urllib.error.URLError, OSError) as e:
                print(f"  cannot reach the server: {e}")
        if found is None:
            plan.append(optional_missing(j, dest))
            continue
        url, size, sha = found
        j = dict(j, url=url)
        if size is None:
            print(f"  server did not report a size; expecting about {human(j['size'])}")
        elif size != j["size"]:
            print(f"  note: server size {human(size)} differs from the file GDX was measured with "
                  f"({human(j['size'])}).")
            print("        It may be a newer upload; it should still work, speed may differ a little.")
        have = 0
        if dest.exists():
            # Only finished downloads get the final name (.part is renamed at the end), so an
            # existing file is never overwritten or appended to.
            final = dest.stat().st_size
            if size is None or final == size:
                print(f"  already present ({human(final)}), skipped."
                      + ("" if size is not None else " (server size unknown, not checked)"))
            else:
                print(f"  warning: {dest.name} is already here but its size ({human(final)}) differs from "
                      f"the server ({human(size)}). Keeping it.")
                print("           To download it again, delete or rename it and run this script again.")
            plan.append(dict(j, dest=dest, size=size, known=j["size"], sha=sha, skip=True))
            continue
        part = dest.with_name(dest.name + ".part")
        if part.exists():
            have = part.stat().st_size
        plan.append(dict(j, dest=dest, size=size, known=j["size"], sha=sha, skip=False, have=have))

    # bytes still to fetch; when the server gave no size, use the size of the measured file
    need = sum((p["size"] if p["size"] is not None else p["known"]) - p["have"]
               for p in plan if p and not p["skip"])
    free = shutil.disk_usage(mdir).free
    if need > 0:
        print(f"\nTo download: {human(need)}; free on disk: {human(free)}")
        if free < need + DISK_MARGIN:
            print(f"error: not enough free disk space in {mdir}. Need {human(need + DISK_MARGIN)} "
                  f"(including {human(DISK_MARGIN)} margin). Free some space and run again.")
            return 1

    ok = True
    for p in plan:
        if p is None:
            ok = False
            continue
        if p.get("missing"):  # optional file that is not available: not an error
            continue
        if not p["skip"]:
            print(f"\nDownloading {p['label']}: {p['name']}")
            t0 = time.time()
            if not download(p["url"], p["dest"], p["size"], a.hf_token):
                if p.get("optional"):
                    print(f"  {p['label']} not downloaded: {EVICTOR_OFF}")
                else:
                    ok = False
                continue
            print(f"  done in {int(time.time() - t0)} s -> {p['dest']}")
        if p.get("sha256"):  # small file with a fixed hash: always checked
            got = sha256_file(p["dest"])
            if got == p["sha256"]:
                print(f"  {p['name']}: sha256 OK")
            else:
                bad = p["dest"].with_name(p["dest"].name + ".bad")
                os.replace(p["dest"], bad)
                print(f"  {p['name']}: sha256 MISMATCH (got {got}, expected {p['sha256']}); moved to {bad.name}.")
                print(f"  {EVICTOR_OFF}" if p.get("optional") else "  Run again to download it again.")
                ok &= bool(p.get("optional"))
            continue
        if a.verify:
            if not p["sha"]:
                print(f"  {p['name']}: no sha256 from the server, cannot verify.")
                continue
            if is_verified(p["dest"], p["sha"]):        # verify file integrity
              print(f"   {p['name']}: already verified, skipped")
              continue
            print(f"  checking sha256 of {p['name']} ...")
            got = sha256_file(p["dest"])
            if got == p["sha"]:
                print("  sha256 OK")
                mark_verified(p["dest"], p["sha"])
            else:
                print(f"  sha256 MISMATCH: got {got}, expected {p['sha']}")
                print(f"  Delete {p['dest']} and run again.")
                ok = False

    print()
    print("All files ready." if ok else "Some files are missing; see the messages above.")
    print(f"Next: {GDX_CMD} check")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Run the script again to resume.")
        sys.exit(130)
