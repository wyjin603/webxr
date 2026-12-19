#!/usr/bin/env python3
"""Pull capture files out of the Supabase bucket the WebXR page uploads to.

The page (index.html) PUTs each export to  <bucket>/data/<filename>  where
filename is one of
    raw_audio_stereo_<TS>.wav / .txt
    xr_path_log_<TS>.csv
This script lists that prefix and downloads anything missing, grouping the three
files of one session together by timestamp.

    python3 pull_supabase.py --list
    python3 pull_supabase.py --out ../../paper_plot/user/_inbox
    python3 pull_supabase.py --out ../../paper_plot/user/room24 --since 2026-12-18
"""
import argparse, json, os, re, sys, urllib.parse, urllib.request, urllib.error

URL    = os.environ.get("SUPABASE_URL",    "https://hfuydqhhkvgcpktfwkgj.supabase.co").rstrip("/")
KEY    = os.environ.get("SUPABASE_KEY",    "sb_publishable_xpN2VmASj7yO9HxBLwaH1w_qZT0c1pF")
BUCKET = os.environ.get("SUPABASE_BUCKET", "dataxr")
PREFIX = os.environ.get("SUPABASE_PREFIX", "data")
TS = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:_[A-Z]{2,4})?)")


def _req(path, data=None, method="GET"):
    req = urllib.request.Request(f"{URL}{path}", method=method,
                                 data=json.dumps(data).encode() if data is not None else None)
    req.add_header("apikey", KEY); req.add_header("Authorization", f"Bearer {KEY}")
    if data is not None: req.add_header("Content-Type", "application/json")
    return urllib.request.urlopen(req, timeout=60)


def listing():
    out, offset = [], 0
    while True:
        body = {"prefix": PREFIX, "limit": 100, "offset": offset,
                "sortBy": {"column": "name", "order": "asc"}}
        try:
            objs = json.load(_req(f"/storage/v1/object/list/{BUCKET}", body, "POST"))
        except urllib.error.HTTPError as e:
            sys.exit(f"list failed: HTTP {e.code} {e.read()[:200].decode(errors='replace')}")
        except urllib.error.URLError as e:
            sys.exit(f"list failed: {e.reason}")
        if isinstance(objs, dict):
            sys.exit(f"list failed: {json.dumps(objs)[:200]}\n"
                     "(statusCode 544 = the project is paused or still restoring)")
        if not objs: break
        out += objs
        if len(objs) < 100: break
        offset += len(objs)
    # list() returns names relative to the prefix; keep the full object path
    res = []
    for o in out:
        n = o.get("name")
        if not n or n.endswith("/"):
            continue
        o["path"] = f"{PREFIX}/{n}" if PREFIX and not n.startswith(PREFIX + "/") else n
        res.append(o)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="download into this directory")
    ap.add_argument("--since", default=None, help="only sessions whose timestamp starts >= this (YYYY-MM-DD)")
    ap.add_argument("--list", action="store_true", help="list sessions and exit")
    a = ap.parse_args()

    objs = listing()
    sessions = {}
    for o in objs:
        m = TS.search(o["name"])
        sessions.setdefault(m.group(1) if m else "(no timestamp)", []).append(o)

    keys = sorted(sessions)
    if a.since:
        keys = [k for k in keys if k[:10] >= a.since]
    print(f"{len(objs)} objects, {len(keys)} sessions"
          + (f" since {a.since}" if a.since else ""))
    for k in keys:
        files = sessions[k]
        kinds = "".join(sorted({".wav" if f["name"].endswith(".wav")
                                else ".csv" if f["name"].endswith(".csv")
                                else ".txt" if f["name"].endswith(".txt") else "?"
                                for f in files}))
        size = sum((f.get("metadata") or {}).get("size", 0) for f in files)
        flag = "" if kinds == ".csv.txt.wav" else "   <-- incomplete"
        print(f"  {k}  {len(files)} files {kinds}  {size/1e6:6.1f} MB{flag}")

    if a.list or not a.out: return
    os.makedirs(a.out, exist_ok=True)
    got = 0
    for k in keys:
        for f in sessions[k]:
            dest = os.path.join(a.out, os.path.basename(f["name"]))
            if os.path.exists(dest):
                continue
            url = f"{URL}/storage/v1/object/{BUCKET}/{urllib.parse.quote(f['path'])}"
            req = urllib.request.Request(url)
            req.add_header("apikey", KEY); req.add_header("Authorization", f"Bearer {KEY}")
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as fh:
                while chunk := r.read(1 << 20): fh.write(chunk)
            got += 1
            print(f"  downloaded {os.path.basename(f['name'])}")
    print(f"{got} new files into {a.out}")


if __name__ == "__main__":
    main()
