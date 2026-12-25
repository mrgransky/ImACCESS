# Library of Congress Thesaurus for Graphic Materials (TGM)

## Download, Verification, Debugging, and Pipeline Integration Guide

This guide describes how to download, verify, debug, and parse the **Thesaurus for Graphic Materials (TGM)** from the Library of Congress Linked Data Service for use in the Auditable Supervision Framework (ImACCESS).

---

## 0. TL;DR - Quick Start

Run these commands in order if you just need the data:

```bash
curl -L -O --retry 3 --retry-delay 2 \
  -H "User-Agent: ImACCESS-Research (contact: farid.alijani@tuni.fi)" \
  "https://id.loc.gov/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz"

gunzip graphicMaterials.skosrdf.jsonld.gz
ls -lh graphicMaterials.skosrdf.jsonld
wc -l graphicMaterials.skosrdf.jsonld
```

Expected result: one 25 MB file with 13,343 lines.

---

## 1. What This Vocabulary Is

The Thesaurus for Graphic Materials (TGM) is an official controlled vocabulary maintained by the Library of Congress, Prints and Photographs Division. It is built specifically for indexing visual materials such as historical photographs, prints, posters, drawings, and architectural records.

Unlike general vocabularies such as WordNet or Wikidata, every term in TGM exists because it can be depicted visually.

The dump contains two layers:

1. 7,855 Authorized Concepts (`skos:Concept`): canonical visual subjects with preferred labels, synonyms, and hierarchy.
2. 5,488 Non-Postable Terms (`skosxl:Label`): deprecated, colloquial, or variant phrases that point to an authorized concept via an rdfs:seeAlso USE reference. Example: `1970s -> Nineteen seventies`.

Research use in ImACCESS:

- Stage 3-4: deterministic canonicalization before embedding clustering
- Stage 2: prior for visual manifestability in modality-conflict detection
- Stage 5 and evaluation: hierarchy-aware metrics using broader and narrower relations

---

## 2. Dataset Specifications

- Publisher: Library of Congress Linked Data Service (id.loc.gov)
- Standard: SKOS and SKOS-XL
- Format: Newline-Delimited JSON-LD, also called JSON Lines or NDJSON. Each line is one independent JSON object.
- Download URL: `https://id.loc.gov/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz`
- Compressed size: about 2.1 MB
- Uncompressed size: about 25 MB
- Total records: 13,343 lines
- Authorized concepts: 7,855
- Non-postable cross-references: 5,488

---

## 3. Download Procedure

Do not use `https://id.loc.gov/vocabulary/graphicMaterials.json`. That endpoint tries to serialize the whole ontology dynamically and returns HTTP 504 Gateway Timeout. Always use the pre-built static file under `/download/vocabulary/`.

### 3.1 Download the archive

```bash
curl -L -O --retry 3 --retry-delay 2 \
  -H "User-Agent: ImACCESS-Research (contact: farid.alijani@tuni.fi)" \
  "https://id.loc.gov/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz"
```

### 3.2 Uncompress

```bash
gunzip graphicMaterials.skosrdf.jsonld.gz
```

After this step you should have:

```text
graphicMaterials.skosrdf.jsonld
```

---

## 4. Terminal Inspection and Verification

### 4.1 Check file size

```bash
ls -lh graphicMaterials.skosrdf.jsonld
```

Expected:

```text
-rw-rw-r-- 1 user group 25M ... graphicMaterials.skosrdf.jsonld
```

### 4.2 Check line count

Each line is one authority record. The count must be 13,343.

```bash
wc -l graphicMaterials.skosrdf.jsonld
```

Expected:

```text
13343 graphicMaterials.skosrdf.jsonld
```

### 4.3 Inspect raw structure

```bash
head -n 2 graphicMaterials.skosrdf.jsonld | cut -c 1-200
```

You should see lines starting with:

```text
{"@context": "http://id.loc.gov/vocabulary/context.json", "@graph": [{"@id": ...
```

### 4.4 Pretty-print one record

Use Python to inspect the first record in readable form:

```bash
python3 - <<'PY'
import json
with open("graphicMaterials.skosrdf.jsonld", encoding="utf-8") as f:
    first = json.loads(next(f))
print("keys:", list(first.keys()))
print("@id:", first["@id"])
print("nodes in @graph:", len(first["@graph"]))
for n in first["@graph"][:3]:
    print("-", n.get("@id"), n.get("@type"))
PY
```

---

## 5. Python Verification Scripts

Important: do not use `json.load(open(...))` on the whole file. The file is NDJSON and must be read line by line with `json.loads(line)`.

### 5.1 Structural NDJSON validation

This checks that all 13,343 lines are valid JSON.

```bash
python3 - <<'PY'
import json

path = "graphicMaterials.skosrdf.jsonld"
records = []

with open(path, encoding="utf-8") as f:
    for line_no, line in enumerate(f, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"Invalid JSON on line {line_no}: {e}")
            break

print("Parsed records:", len(records))
if records:
    first = records[0]
    print("First record type:", type(first).__name__)
    print("First record keys:", list(first.keys()))
PY
```

Expected output:

```text
Parsed records: 13343
First record type: dict
First record keys: ['@context', '@graph', '@id']
```

### 5.2 SKOS semantic extraction validation

This separates authorized concepts from non-postable USE references and verifies zero skipped records.

```bash
python3 - <<'PY'
import json
from collections import Counter

def as_list(x):
    return [] if x is None else x if isinstance(x, list) else [x]

def val(x):
    return x.get("@value") if isinstance(x, dict) else x

def ids(x):
    return [d["@id"] for d in as_list(x)]

concepts = {}
use_refs = {}
skipped = Counter()

with open("graphicMaterials.skosrdf.jsonld", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        entry = json.loads(line)

        # Find the node this line is actually about, ignore stubs
        main = next((n for n in entry["@graph"]
                     if n.get("@id", "").endswith(entry["@id"])), None)

        if main is None:
            skipped["no main node"] += 1
            continue

        types = as_list(main.get("@type"))

        if "skos:Concept" in types:
            concepts[main["@id"]] = {
                "label":    val(main.get("skos:prefLabel")),
                "alt":      [val(a) for a in as_list(main.get("skos:altLabel"))],
                "broader":  ids(main.get("skos:broader")),
                "narrower": ids(main.get("skos:narrower")),
                "related":  ids(main.get("skos:related")),
            }
        elif "skosxl:Label" in types:
            use_refs[val(main.get("skosxl:literalForm"))] = ids(main.get("rdfs:seeAlso"))
        else:
            skipped[str(types)] += 1

print("--- Verification Results ---")
print(f"Authorized Concepts : {len(concepts):,}")
print(f"Non-postable Terms  : {len(use_refs):,}")
print(f"Skipped Records     : {dict(skipped)}")
print("\nSample Non-postable Mapping:")
for term, targets in list(use_refs.items())[:5]:
    resolved = [concepts[t]["label"] for t in targets if t in concepts]
    print(f"  {term!r} -> {resolved}")
PY
```

Expected output:

```text
--- Verification Results ---
Authorized Concepts : 7,855
Non-postable Terms  : 5,488
Skipped Records     : {}

Sample Non-postable Mapping:
  '1970s' -> ['Nineteen seventies']
  '3-in-1 pictures' -> ['Three-in-one pictures']
  '3-legged racing' -> ['Three-legged racing']
  '70s' -> ['Nineteen seventies']
  'Äac prints' -> ['Photochrom prints']
```

---

## 6. Build Pipeline Artifacts

Do not parse the 25 MB raw file during training. Compile it once into two fast JSON files:

1. `tgm_canonical_resolver.json`: case-insensitive O(1) lookup from any alias to canonical label
2. `tgm_concept_graph.json`: taxonomy with broader, narrower, and related links

```bash
python3 - <<'PY'
import json

def as_list(x):
    return [] if x is None else x if isinstance(x, list) else [x]

def val(x):
    return x.get("@value") if isinstance(x, dict) else x

def ids(x):
    return [d["@id"] for d in as_list(x)]

concepts, use_refs = {}, {}

with open("graphicMaterials.skosrdf.jsonld", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        entry = json.loads(line)
        main = next((n for n in entry["@graph"]
                     if n.get("@id", "").endswith(entry["@id"])), None)
        if main is None:
            continue
        types = as_list(main.get("@type"))
        if "skos:Concept" in types:
            concepts[main["@id"]] = {
                "label":    val(main.get("skos:prefLabel")),
                "alt":      [val(a) for a in as_list(main.get("skos:altLabel"))],
                "broader":  ids(main.get("skos:broader")),
                "narrower": ids(main.get("skos:narrower")),
                "related":  ids(main.get("skos:related")),
            }
        elif "skosxl:Label" in types:
            use_refs[val(main.get("skosxl:literalForm"))] = ids(main.get("rdfs:seeAlso"))

resolver = {}

# Map non-postable terms to canonical label
for nonpost, targets in use_refs.items():
    if nonpost:
        labels = [concepts[t]["label"] for t in targets if t in concepts and concepts[t]["label"]]
        if labels:
            resolver[nonpost.lower().strip()] = labels[0]

# Map canonical labels and altLabels to canonical label
for cid, data in concepts.items():
    pref = data["label"]
    if not pref:
        continue
    resolver[pref.lower().strip()] = pref
    for alt in data["alt"]:
        if alt:
            resolver[alt.lower().strip()] = pref

with open("tgm_canonical_resolver.json", "w", encoding="utf-8") as f:
    json.dump(resolver, f, indent=2, ensure_ascii=False)

with open("tgm_concept_graph.json", "w", encoding="utf-8") as f:
    json.dump(concepts, f, indent=2, ensure_ascii=False)

print(f"Saved tgm_canonical_resolver.json with {len(resolver):,} entry terms")
print(f"Saved tgm_concept_graph.json with {len(concepts):,} concepts")
PY
```

Verify the artifacts:

```bash
ls -lh tgm_canonical_resolver.json tgm_concept_graph.json
python3 -c "import json; print(len(json.load(open('tgm_canonical_resolver.json'))), 'resolver entries')"
```

Test canonicalization:

```bash
python3 - <<'PY'
import json
resolver = json.load(open("tgm_canonical_resolver.json", encoding="utf-8"))
def canon(s):
    return resolver.get(s.lower().strip(), s)
for t in ["1970s", "Four-H clubs", "Abacuses", "Deserted buildings", "Random Unmatched Term"]:
    print(f"{t!r} -> {canon(t)!r}")
PY
```

---

## 7. Debugging Guide

### 7.1 HTTP 504 Gateway Timeout

Symptom:

```text
error code: 504
```

Cause: you requested `https://id.loc.gov/vocabulary/graphicMaterials.json`, which forces dynamic serialization and times out.

Fix: use only the static bulk URL:

```text
https://id.loc.gov/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz
```

Debug with verbose headers:

```bash
curl -v -L -H "Accept: application/ld+json" \
  -H "User-Agent: ImACCESS-Research (contact: farid.alijani@tuni.fi)" \
  "https://id.loc.gov/vocabulary/graphicMaterials.json" 2>&1 | head -n 60
```

If you see `HTTP/2 504` and `server: cloudflare`, it confirms a server-side timeout, not a local network problem.

### 7.2 gunzip fails with not in gzip format

Symptom:

```text
gzip: graphicMaterials.skosrdf.jsonld.gz: not in gzip format
```

Cause: the download returned an HTML error page instead of a gzip file. The file will be very small, around 13 KB.

Diagnose:

```bash
file graphicMaterials.skosrdf.jsonld.gz
ls -lh graphicMaterials.skosrdf.jsonld.gz
head -n 15 graphicMaterials.skosrdf.jsonld.gz
```

If output shows `HTML document` or `404 Not Found`, delete it and re-download:

```bash
rm -f graphicMaterials.skosrdf.jsonld.gz
curl -L -O -H "User-Agent: ImACCESS-Research (contact: farid.alijani@tuni.fi)" \
  "https://id.loc.gov/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz"
```

### 7.3 Python JSONDecodeError Extra data

Symptom:

```text
json.decoder.JSONDecodeError: Extra data: line 2 column 1
```

Cause: calling `json.load(f)` on the whole file. The file is NDJSON, not a single JSON array.

Fix: iterate line by line:

```python
import json
with open("graphicMaterials.skosrdf.jsonld", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            record = json.loads(line)
```

### 7.4 List all available TGM download formats

If the URL changes in future, list the official download index:

```bash
curl -sL "https://id.loc.gov/download/" | grep -iE "graphicMaterials|tgm" | grep -oP 'href="[^"]+"'
```

You should see entries such as:

```text
href="/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz"
href="/download/vocabulary/graphicMaterials.madsrdf.xml.gz"
href="/download/vocabulary/graphicMaterials.skosrdf.ttl.gz"
```

Use the `skosrdf.jsonld.gz` variant for this project.

### 7.5 Check remote headers without downloading

```bash
curl -I "https://id.loc.gov/download/vocabulary/graphicMaterials.skosrdf.jsonld.gz"
```

Look for `HTTP/2 303` redirecting to `lds-downloads.s3.amazonaws.com` or `HTTP/2 200` with gzip content type. This confirms the endpoint is alive.

### 7.6 Duplicate concepts in naive parsing

Symptom: naive parsing reports about 45,069 concepts instead of 7,855.

Cause: each `@graph` embeds stub nodes for related, broader, and narrower concepts. Counting every `skos:Concept` node counts duplicates.

Fix: only parse the main node where `node.@id` matches `entry.@id`, as done in Section 5.2.

---

## 8. Integration Notes for ImACCESS

Suggested file layout:

```text
Auditable-Supervision-Framework/
  data/
    external/
      tgm/
        graphicMaterials.skosrdf.jsonld
        tgm_canonical_resolver.json
        tgm_concept_graph.json
  TGM_VOCABULARY_GUIDE.md
```

Suggested usage:

- Stage 1: normalize free-text VLM and LLM labels with `tgm_canonical_resolver.json` before clustering.
- Stage 3-4: exact-match reduction first, then agglomerative clustering only on residuals.
- Stage 5 and eval: use `tgm_concept_graph.json` broader and narrower edges for hierarchical distance.

Example resolver function:

```python
import json

with open("tgm_canonical_resolver.json", encoding="utf-8") as f:
    TGM = json.load(f)

def canonicalize_label(label: str) -> str:
    return TGM.get(label.lower().strip(), label)
```

---

## 9. Reproducibility Checklist

Record these in your experiment logs:

- [ ] Download URL used
- [ ] Download date
- [ ] Uncompressed SHA or byte size: run `sha256sum graphicMaterials.skosrdf.jsonld`
- [ ] Line count: `13343`
- [ ] Authorized concepts: `7855`
- [ ] Non-postable terms: `5488`
- [ ] Skipped: `0`

Generate checksum:

```bash
sha256sum graphicMaterials.skosrdf.jsonld > tgm.sha256
cat tgm.sha256
```

---

## 10. References

- Library of Congress Linked Data Service: <https://id.loc.gov/>
- Bulk downloads: <https://id.loc.gov/download/>
- TGM search interface: <https://www.loc.gov/pictures/collection/tgm/>
- SKOS reference: <https://www.w3.org/TR/skos-reference/>

```
