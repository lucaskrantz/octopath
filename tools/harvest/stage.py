"""Download every planned file into data/staging, verify publisher hashes, record SHA-256."""
import hashlib, json, os, sys, time, urllib.request, urllib.error, concurrent.futures, subprocess
from pathlib import Path

ROOT = Path("/Users/lucas/PythonProjects/octopath")
STAGING = ROOT / "data" / "staging"
UA = {"User-Agent": "OctopathDatasetHarvest/1.0 (dataset assembly; contact: local operator)"}
EXT = {"video/webm": ".webm", "video/mp4": ".mp4", "video/mpeg": ".mpg", "video/ogg": ".ogv",
       "application/ogg": ".ogv", "video/quicktime": ".mov", "video/x-msvideo": ".avi"}

def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download(url, dest, expect_size=None, expect_md5=None, expect_sha1=None, tries=6):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expect_size in (None, dest.stat().st_size):
            return "cached"
    for attempt in range(tries):
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            size = tmp.stat().st_size
            if expect_size is not None and size != expect_size:
                raise ValueError(f"size {size} != {expect_size}")
            if expect_md5 and digest(tmp, "md5") != expect_md5:
                raise ValueError("md5 mismatch")
            if expect_sha1 and digest(tmp, "sha1") != expect_sha1:
                raise ValueError("sha1 mismatch")
            tmp.replace(dest)
            return "downloaded"
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if attempt == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 45 * (attempt + 1)
            print(f"    retry {attempt+1} {dest.name}: HTTP {e.code}, waiting {wait}s")
            time.sleep(wait)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == tries - 1:
                raise
            print(f"    retry {attempt+1} {dest.name}: {e}")
            time.sleep(4 * (attempt + 1))

def probe_video(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,duration:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    meta = json.loads(out.stdout or "{}")
    streams = meta.get("streams", [])
    video = [s for s in streams if s.get("codec_type") == "video"]
    if not video:
        return None
    v = video[0]
    return dict(codec=v.get("codec_name"), width=v.get("width"), height=v.get("height"),
                duration=float(meta.get("format", {}).get("duration") or 0))

def jobs():
    plan = json.load(open("plan.json"))
    out = []
    for s in plan["commons"]:
        for a in s["assets"]:
            name = a["asset_id"] + Path(a["reference"].split("?")[0]).suffix.lower()
            out.append(dict(kind="commons", source_id=s["source_id"], asset=a,
                            dest=STAGING / s["source_id"] / name, size=a["size_bytes"], sha1=a["sha1"]))
    for s in plan["figshare"]:
        for a in s["assets"]:
            name = a["asset_id"] + Path(a["filename"]).suffix.lower()
            out.append(dict(kind="figshare", source_id=s["source_id"], asset=a,
                            dest=STAGING / s["source_id"] / name, size=a["size_bytes"], md5=a["md5"]))
    for s in plan["inat"]:
        for a in s["assets"]:
            out.append(dict(kind="inat", source_id=s["source_id"], asset=a,
                            dest=STAGING / s["source_id"] / (a["asset_id"] + ".jpg")))
    return out

def work(job):
    a = job["asset"]
    try:
        state = download(a["reference"], job["dest"], job.get("size"), job.get("md5"), job.get("sha1"))
        sha = digest(job["dest"], "sha256")
        size = job["dest"].stat().st_size
        info = None
        if a["media_type"] == "video":
            info = probe_video(job["dest"])
            if info is None:
                return dict(job=job["asset"]["asset_id"], source_id=job["source_id"], ok=False,
                            reason="no decodable video stream")
        job["asset"].update(size_bytes=size, sha256=sha, reference=f"../data/staging/{job['source_id']}/{job['dest'].name}")
        return dict(job=a["asset_id"], source_id=job["source_id"], ok=True, state=state, bytes=size, info=info)
    except Exception as e:
        return dict(job=a["asset_id"], source_id=job["source_id"], ok=False, reason=str(e))

if __name__ == "__main__":
    only = sys.argv[1:] or ["commons", "figshare", "inat"]
    alljobs = [j for j in jobs() if j["kind"] in only]
    print("jobs:", len(alljobs), "bytes:", round(sum(j.get("size") or 0 for j in alljobs) / 1e9, 2), "GB")
    results = []
    workers = 1 if only == ["commons"] else 8
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, j): j for j in alljobs}
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            r = fut.result()
            results.append(r)
            done += 1
            if not r["ok"]:
                print(f"  FAIL {r['job']}: {r['reason']}")
            elif done % 25 == 0 or r["bytes"] > 50e6:
                print(f"  {done}/{len(alljobs)} {r['job'][:40]:<40} {r['bytes']/1e6:8.1f}MB {r.get('state','')}")
    ok = [r for r in results if r["ok"]]
    print(f"ok {len(ok)} failed {len(results)-len(ok)} bytes {sum(r['bytes'] for r in ok)/1e9:.2f}GB")
    json.dump(results, open("stage_results.json", "w"), indent=1)
    plan = json.load(open("plan.json"))
    for s in plan["commons"]:
        for a in s["assets"]:
            info = next((r["info"] for r in results if r["job"] == a["asset_id"] and r["ok"]), None)
            print(f"   {a['asset_id'][:44]:<44} {a.get('sha256','')[:12]} {info}")
