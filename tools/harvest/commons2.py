import json, re, time
from cw import api

queries = [
 "octopus filetype:video", "octopoda filetype:video", "octopodidae filetype:video",
 "Octopus vulgaris filetype:video", "Enteroctopus filetype:video", "Amphioctopus filetype:video",
 "poulpe filetype:video", "pulpo filetype:video", "cephalopod filetype:video",
]
titles = {}
for q in queries:
    d = api(dict(action="query", list="search", srsearch=q, srnamespace=6, srlimit=100))
    for r in d["query"]["search"]:
        titles[r["title"]] = r.get("size")
    print(q, len(d["query"]["search"]))
print("candidates:", len(titles))
json.dump(sorted(titles), open("commons_titles.json","w"), indent=1)
