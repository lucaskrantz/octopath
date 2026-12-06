import json, urllib.request, time, urllib.error, os

UA = {"User-Agent": "OctopathDatasetHarvest/1.0 (dataset assembly; contact: lucas)"}
ALLOWED = {"cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}
BASE = ("https://api.inaturalist.org/v1/observations?taxon_id=47458&quality_grade=research"
        "&photo_license=cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa")

def fetch(params, tries=5):
    u = BASE + "&" + "&".join(f"{k}={v}" for k, v in params.items())
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception as e:
            print("  retry", params, a, e); time.sleep(6 * (a + 1))
    raise RuntimeError(f"failed {params}")

lo = fetch(dict(per_page=1, order_by="id", order="asc"))["results"][0]["id"]
hi = fetch(dict(per_page=1, order_by="id", order="desc"))["results"][0]["id"]
print("id range", lo, hi)

obs, seen = [], set()
anchors = [lo + (hi - lo) * i // 8 for i in range(1, 9)]
for anchor in anchors:
    time.sleep(3)
    page = fetch(dict(per_page=200, order_by="id", order="desc", id_below=anchor))
    for o in page["results"]:
        if o["id"] not in seen:
            seen.add(o["id"]); obs.append(o)
    print("anchor", anchor, "cumulative obs", len(obs))

sel = []
for o in obs:
    photos = [ph for ph in o.get("photos", []) if ph.get("license_code") in ALLOWED]
    if not photos:
        continue
    ph = photos[0]
    sel.append(dict(obs_id=o["id"], login=o["user"]["login"], observed_on=o.get("observed_on"),
                    place=o.get("place_guess"), taxon=o["taxon"]["name"], taxon_id=o["taxon_id"],
                    uri=o["uri"], photo_id=ph["id"], license=ph["license_code"],
                    attribution=ph.get("attribution"), dims=ph.get("original_dimensions"),
                    url=ph["url"].replace("square", "large")))
sel.sort(key=lambda x: x["obs_id"])
json.dump(sel, open("inat_selection.json", "w"), indent=1)
from collections import Counter
print("usable obs:", len(sel))
print("licenses:", Counter(s["license"] for s in sel))
print("taxa:", Counter(s["taxon"] for s in sel).most_common(12))
print("no-date:", sum(1 for s in sel if not s["observed_on"]))
