import json, urllib.request, urllib.parse, time, os, hashlib

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "OctopathDatasetHarvest/1.0 (https://github.com/lucaskrantz/octopath; dataset assembly; contact: local operator)"}
os.makedirs("cache", exist_ok=True)

def api(params, tries=6):
    params = dict(params); params["format"] = "json"
    url = API + "?" + urllib.parse.urlencode(params)
    key = "cache/" + hashlib.sha256(url.encode()).hexdigest()[:24] + ".json"
    if os.path.exists(key):
        return json.load(open(key))
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            if "error" in data and data["error"].get("code") == "maxlag":
                raise RuntimeError("maxlag")
            json.dump(data, open(key, "w"))
            time.sleep(1.2)
            return data
        except Exception as e:
            wait = 5 * (attempt + 1)
            print(f"  retry {attempt+1} after {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError("api failed " + url)
