"""Build the harvest plan: which files, from where, grouped how."""
import json, re, collections

def slug_full(s):
    s = re.sub(r"^File:", "", s)
    s = re.sub(r"\.(webm|ogv|ogg|mp4|mpg|mpeg|mov|avi|mkv|jpg|jpeg|png)$", "", s, flags=re.I)
    s = re.sub(r"(?i)^video_?\d*[_-]?|^supplementary[_-]?", "", s)
    s = s.replace("Осьминог в Красном море", "")
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return re.sub(r"-+", "-", s)

def short(s, limit=44):
    core = slug_full(s)
    if len(core) <= limit:
        return core
    return (core[: limit - 13].rstrip("-") + "-" + core[-11:]).strip("-")

DROP_TITLE = ("bioscoop", "marine-submergence", "Steller sea lions", "Uluciala", "Anatomie Oktopus",
              "Sannakji", "Naut1000", "Monterey Bay Aquarium 9", "Octopus-and-crab", "OctopusFeedingCSS.ogg")
PAPER_SOURCES = {
 "Behavior-and-Body-Patterns-of-the-Larger-Pacific-Striped-Octopus": dict(
    source_id="commons-plos-striped-octopus",
    creator="R. L. Caldwell, R. Ross, A. Rodaniche and C. L. Huffard",
    license="CC BY 4.0",
    attribution=("Caldwell RL, Ross R, Rodaniche A, Huffard CL (2015). Behavior and Body Patterns of the Larger "
                 "Pacific Striped Octopus. PLOS ONE 10(8): e0134152, supplemental movies, via Wikimedia Commons. "
                 "https://doi.org/10.1371/journal.pone.0134152"),
    group="commons-plos-0134152-striped-octopus"),
 "Chemical-Tools-of-Octopus-maya-during-Crab-Predation": dict(
    source_id="commons-plos-octopus-maya",
    creator="D. Pech-Puch, H. Cruz-Lopez, C. Canche-Ek and collaborators",
    license="CC BY 4.0",
    attribution=("Pech-Puch D, Cruz-Lopez H, Canche-Ek C et al. (2020). Chemical tools of Octopus maya during crab "
                 "predation are also active on conspecifics. PLOS ONE, supplemental movies, via Wikimedia "
                 "Commons. https://doi.org/10.1371/journal.pone.0227965"),
    group="commons-plos-0148922-octopus-maya"),
 "Pull-or-Push-Octopuses-Solve-a-Puzzle-Problem": dict(
    source_id="commons-plos-puzzle-octopus", creator="J. N. Richter, B. Hochner and M. J. Kuba",
    license="CC BY 4.0",
    attribution=("Richter JN, Hochner B, Kuba MJ (2016). Pull or Push? Octopuses Solve a Puzzle Problem. PLOS ONE "
                 "11(3): e0152048, supplemental movies, via Wikimedia Commons. "
                 "https://doi.org/10.1371/journal.pone.0152048"),
    group="commons-plos-0152048-puzzle"),
 "The-Morphology-and-Adhesion-Mechanism-of-Octopus-vulgaris-Suckers": dict(
    source_id="commons-plos-sucker-morphology", creator="F. Tramacere, L. Beccai and M. Kuba",
    license="CC BY 2.5",
    attribution=("Tramacere F, Beccai L, Kuba M, Gozzi A, Bifone A, Mazzolai B (2013). The morphology and adhesion "
                 "mechanism of Octopus vulgaris suckers. PLOS ONE 8(6): e65074, supplemental movies, via Wikimedia "
                 "Commons. https://doi.org/10.1371/journal.pone.0065074"),
    group="commons-plos-0065074-suckers"),
 "Kinematic-decomposition-and-classification-of-octopus-arm-movements": dict(
    source_id="commons-octopus-arm-kinematics",
    creator="I. Zelman, M. Titon, Y. Yekutieli and collaborators",
    license="CC BY 3.0",
    attribution=("Zelman I, Titon M, Yekutieli Y, Hanassy S, Ben-Jacob E, Hochner B (2013). Kinematic decomposition "
                 "and classification of octopus arm movements. Frontiers in Computational Neuroscience, movies via "
                 "Wikimedia Commons. https://doi.org/10.3389/fncom.2013.00060"),
    group="commons-arm-kinematics"),
}
NOAA_MATCH = ("ghostlike", "flapjack", "graneledone", "hohonu moana", "wk215")

def commons_sources():
    recs = json.load(open("commons_info.json"))
    sources, drops = {}, []
    octo = re.compile(r"octop|poulpe|pulpo|octopod", re.I)
    off = re.compile(r"rhizostoma|cuttlefish|squid|calamar|sepia|nautilus|jellyfish|seiche", re.I)
    rej = re.compile(r"cook|cuisine|recipe|takoyaki|mukbang|market|sushi|restaurant|neon|scanner|octopus card|"
                     r"doctor octopus|spider-man|logo|2 girls|music|drawing|painting|bolinho|arancine|salad|grill|"
                     r"낙지|문어|porn|tube station|reader", re.I)
    for r in recs:
        title, hay = r["title"], f"{r['title']} {r['desc']} {r['cats']}"
        if any(d.lower() in title.lower() for d in DROP_TITLE):
            drops.append((title, "listed")); continue
        if not octo.search(hay):
            drops.append((title, "not octopus")); continue
        if off.search(title):
            drops.append((title, "other taxon")); continue
        if rej.search(hay):
            drops.append((title, "excluded subject")); continue
        entry = dict(asset_id=short(title), reference=r["url"], size_bytes=r["size"], media_type="video",
                     camera_mode="unknown", sha1=r["sha1"], title=title, license=r["license"],
                     artist=r["artist"] or r["uploader"])
        paper = next((k for k in PAPER_SOURCES if k in title), None)
        if any(m in title.lower() for m in NOAA_MATCH):
            sid = "commons-noaa-deep-sea"
            if sid not in sources:
                sources[sid] = dict(
                    source_id=sid, reference="https://commons.wikimedia.org/wiki/Category:Videos_of_octopuses",
                    creator="NOAA Office of Ocean Exploration and Research",
                    version="retrieved 2026-12-05", license="Public domain (US federal government work)",
                    attribution=("NOAA Office of Ocean Exploration and Research expedition footage, public domain, "
                                 "via Wikimedia Commons. Each file page names the cruise and dive."),
                    notes="Deep-sea ROV dive footage from five separate dives.", assets=[])
            sources[sid]["assets"].append(dict(entry, recording_group_id="commons-noaa-" + short(title, 30)))
        elif title.startswith("File:Krake (Octopus vulgaris)"):
            sid = "commons-kora27-red-sea"
            if sid not in sources:
                sources[sid] = dict(
                    source_id=sid, reference="https://commons.wikimedia.org/wiki/Special:Search?search=Krake+Octopus",
                    creator="Kora27", version="retrieved 2026-12-05", license="CC BY-SA 4.0",
                    attribution=("Kora27, Octopus vulgaris in the Red Sea, Egypt, Wikimedia Commons, CC BY-SA 4.0. "
                                 "Derived clips must stay under the same licence."),
                    notes="Diver-operated camera at one Red Sea reef; four clips from the same visit.", assets=[])
            sources[sid]["assets"].append(dict(entry, recording_group_id="commons-kora27-red-sea"))
        elif paper:
            spec = PAPER_SOURCES[paper]
            sid = spec["source_id"]
            if sid not in sources:
                sources[sid] = dict(source_id=sid,
                                    reference="https://commons.wikimedia.org/wiki/Special:Search?search=" + paper,
                                    creator=spec["creator"], version="retrieved 2026-12-05",
                                    license=spec["license"], attribution=spec["attribution"],
                                    notes="Peer-reviewed supplementary movies mirrored on Wikimedia Commons.",
                                    assets=[])
            sources[sid]["assets"].append(dict(entry, recording_group_id=spec["group"]))
        else:
            sid = "commons-misc-octopus-clips"
            if sid not in sources:
                sources[sid] = dict(
                    source_id=sid, reference="https://commons.wikimedia.org/wiki/Category:Videos_of_octopuses",
                    creator="Wikimedia Commons contributors (authors listed per clip below)",
                    version="retrieved 2026-12-05",
                    license="Mixed Creative Commons and public domain, stated per clip below",
                    attribution=("Each clip is credited to its Commons author under that clip's licence, listed in "
                                 "this source's notes."), notes="", assets=[])
            sources[sid]["assets"].append(dict(entry, recording_group_id="commons-" + short(title, 36)))
    misc = sources["commons-misc-octopus-clips"]
    misc["notes"] = "Per-clip credit: " + "; ".join(
        f"{a['asset_id']} = {a['artist']} ({a['license']})" for a in misc["assets"]) + "."
    return list(sources.values()), drops

FIGSHARE_KEEP = {5951587, 5951590, 5951593, 5951596, 5951599, 34021392, 23574264, 8052482,
                 20725027, 20725036, 20725039, 20725042, 9209522, 29494452, 20341842, 4239260,
                 1558261, 13622684}

def figshare_sources():
    articles = [a for a in json.load(open("figshare_videos.json")) if a["id"] in FIGSHARE_KEEP]
    out = []
    for a in sorted(articles, key=lambda x: x["id"]):
        sid = f"figshare-{a['id']}"
        licence = a["license"] or "Not stated by the publisher; used under the operator's any-licence approval"
        authors = "; ".join(a["authors"])[:200]
        out.append(dict(
            source_id=sid, reference=f"https://figshare.com/articles/{a['id']}", creator=authors,
            version=f"figshare article published {a['published'][:10]}", license=licence,
            attribution=f"{authors} ({a['published'][:4]}). {a['title']}. figshare. https://doi.org/{a['doi']}",
            notes=("Research supplementary video for the cited study; one laboratory and specimen pool. "
                   f"Files: {', '.join(f['name'] for f in a['files'])}"),
            assets=[dict(asset_id=f"{sid}-{short(f['name'], 26)}", reference=f["url"], size_bytes=f["size"],
                         media_type="video", camera_mode="unknown", md5=f["md5"], filename=f["name"],
                         recording_group_id=sid)
                    for f in a["files"]]))
    return out

def inat_sources():
    sel = json.load(open("inat_selection.json"))
    LICENCE = {"cc0": "CC0 1.0 public domain dedication", "cc-by": "CC BY 4.0", "cc-by-sa": "CC BY-SA 4.0",
               "cc-by-nc": "CC BY-NC 4.0", "cc-by-nc-sa": "CC BY-NC-SA 4.0"}
    out = {}
    for row in sel:
        sid = f"inat-octopoda-{row['license']}"
        if sid not in out:
            out[sid] = dict(source_id=sid, reference="https://www.inaturalist.org/taxa/47458-Octopoda",
                            creator="iNaturalist observers (per-photo credits in manifests/attribution.json)",
                            version="iNaturalist research-grade snapshot 2026-12-05",
                            license=LICENCE[row["license"]],
                            attribution=("Observers are credited per photograph by name and licence in "
                                         "data/manifests/attribution.json; each photo links to its iNaturalist "
                                         "observation page."),
                            notes=("Research-grade Octopoda photographs, one per observation, sampled across the "
                                   "observation ID range. Grouped by observer, date and place so repeat sightings "
                                   "of one animal stay in one group."), assets=[])
        out[sid]["assets"].append(dict(
            asset_id=f"inat-{row['obs_id']}", reference=row["url"], media_type="image", camera_mode="unknown",
            recording_group_id=f"inat-{short(row['login'], 20)}-{row['observed_on'] or 'undated'}",
            obs=row["obs_id"], credit=row["attribution"], taxon=row["taxon"], uri=row["uri"]))
    return list(out.values())

def dedupe(plan):
    taken = set()
    for group in plan.values():
        for s in group:
            for a in s["assets"]:
                base, asset_id, n = a["asset_id"], a["asset_id"], 1
                while asset_id in taken:
                    n += 1; asset_id = f"{base}-{n}"
                a["asset_id"] = asset_id
                taken.add(asset_id)
    return taken

if __name__ == "__main__":
    commons, drops = commons_sources()
    plan = dict(commons=commons, figshare=figshare_sources(), inat=inat_sources())
    ids = dedupe(plan)
    json.dump(plan, open("plan.json", "w"), indent=1)
    for k, v in plan.items():
        size = sum(a.get("size_bytes", 0) for s in v for a in s["assets"])
        print(f"{k}: sources={len(v)} assets={sum(len(s['assets']) for s in v)} bytes={size/1e9:.2f}GB")
    print("unique asset ids:", len(ids))
    for s in commons:
        print("##", s["source_id"], len(s["assets"]))
        for a in s["assets"]:
            print(f"   {a['asset_id'][:52]:<52} {a['size_bytes']/1e6:8.1f}MB {a['recording_group_id'][:38]}")
    print("\ndropped:", len(drops))
    for t, why in drops:
        if why != "not octopus":
            print("  ", why, "|", t[:80])
