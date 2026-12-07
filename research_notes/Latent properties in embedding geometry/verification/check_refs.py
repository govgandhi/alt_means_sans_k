"""Check every DOI (Crossref) and arXiv id (arXiv API) in the review's reference list; print title + year found."""
import json, re, sys, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from pathlib import Path

text = Path(sys.argv[1]).read_text()
refs = text.split("# References", 1)[1]
dois = sorted(set(m.rstrip(".") for m in re.findall(r"https://doi\.org/(10\.[^\s)]+)", refs)))
arx = sorted(set(re.findall(r"arXiv:(\d{4}\.\d{4,5})", refs)))
for d in dois:
    try:
        req = urllib.request.Request(f"https://api.crossref.org/works/{urllib.parse.quote(d)}", headers={"User-Agent": "litreview-check"})
        m = json.load(urllib.request.urlopen(req, timeout=30))["message"]
        yr = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        au = (m.get("author") or [{}])[0].get("family")
        print(f"DOI OK  {d} | {au} {yr} | {(m.get('title') or [''])[0][:110]}")
    except Exception as e:
        print(f"DOI FAIL {d} | {e}")
    time.sleep(0.2)
for i in range(0, len(arx), 20):
    q = urllib.parse.urlencode({"id_list": ",".join(arx[i:i+20]), "max_results": 20})
    root = ET.fromstring(urllib.request.urlopen(f"http://export.arxiv.org/api/query?{q}", timeout=60).read())
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for e in root.findall("a:entry", ns):
        aid = e.find("a:id", ns).text.split("/abs/")[-1]
        title = " ".join(e.find("a:title", ns).text.split())
        au = e.find("a:author/a:name", ns).text
        print(f"ARX OK  {aid} | {au} {e.find('a:published', ns).text[:4]} | {title[:110]}")
    time.sleep(3)
