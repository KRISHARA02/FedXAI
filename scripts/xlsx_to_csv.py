"""First sheet of an .xlsx -> CSV, stdlib only (pandas/openpyxl not available everywhere here)."""
import csv, re, sys, zipfile
import xml.etree.ElementTree as ET

N = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
z = zipfile.ZipFile(sys.argv[1])
shared = [("".join(t.text or "" for t in si.iter(f"{{{N['m']}}}t")))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", N)] if "xl/sharedStrings.xml" in z.namelist() else []
rows = []
for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{N['m']}}}row"):
    row = {}
    for c in r.findall("m:c", N):
        col = re.match(r"[A-Z]+", c.get("r")).group()
        idx = 0
        for ch in col:
            idx = idx * 26 + ord(ch) - 64
        v = c.find("m:v", N)
        val = "" if v is None else v.text
        if c.get("t") == "s":
            val = shared[int(val)]
        elif c.get("t") == "inlineStr":
            val = "".join(t.text or "" for t in c.iter(f"{{{N['m']}}}t"))
        row[idx - 1] = val
    rows.append([row.get(i, "") for i in range(max(row) + 1)] if row else [])
with open(sys.argv[2], "w", newline="") as f:
    csv.writer(f).writerows(rows)
