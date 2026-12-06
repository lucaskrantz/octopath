import json, re
from cw import api

titles = json.load(open("commons_titles.json"))
records = []
for i in range(0, len(titles), 25):
    batch = titles[i:i+25]
    d = api(dict(action="query", titles="|".join(batch), prop="imageinfo|videoinfo",
                 iiprop="url|size|mime|sha1|extmetadata|user", viprop="derivatives|url|size"))
    for page in d["query"]["pages"].values():
        ii = (page.get("imageinfo") or [{}])[0]
        vi = (page.get("videoinfo") or [{}])[0]
        if not ii:
            continue
        ext = ii.get("extmetadata", {})
        clean = lambda k, n=400: re.sub(r"<[^>]+>", "", ext.get(k, {}).get("value", "")).strip()[:n]
        records.append(dict(
            title=page["title"], url=ii.get("url"), size=ii.get("size"), mime=ii.get("mime"),
            sha1=ii.get("sha1"), uploader=ii.get("user"),
            artist=clean("Artist", 200), credit=clean("Credit", 300),
            license=ext.get("LicenseShortName", {}).get("value"),
            usage=clean("UsageTerms", 100), date=clean("DateTimeOriginal", 40),
            desc=clean("ImageDescription", 500), cats=clean("Categories", 500),
            derivatives=[{k: dv.get(k) for k in ("src", "type", "width", "height", "title")}
                         for dv in (vi.get("derivatives") or []) if dv.get("type") == "video/webm"],
        ))
    print("fetched", min(i+25, len(titles)), "/", len(titles))
json.dump(records, open("commons_info.json", "w"), indent=1)
print("records:", len(records))
