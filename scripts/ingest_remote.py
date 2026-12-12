"""Upload a folder of documents to a RUNNING deployment through its API (no database password needed on your laptop).

    ERAG_URL=https://agentic_enterprise_rag-api.onrender.com ERAG_ADMIN_KEY=rk_... python scripts/ingest_remote.py sample/docs [--prune]

Front matter (`access: hr, finance`) is honoured, exactly like `agentic_enterprise_rag ingest`. Safe to run repeatedly: unchanged documents are skipped.
"""
import os
import sys
from pathlib import Path

import requests

from agentic_enterprise_rag.ingest import load_directory

URL, KEY = os.environ.get("ERAG_URL", "").rstrip("/"), os.environ.get("ERAG_ADMIN_KEY", "")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not URL or not KEY or not args:
    sys.exit("usage: ERAG_URL=... ERAG_ADMIN_KEY=... python scripts/ingest_remote.py FOLDER [--prune]")
prune = "--prune" in sys.argv
docs, skipped = load_directory(Path(args[0]))
for reason in skipped:
    print("skipped:", reason)
if prune and len(docs) > 50:
    sys.exit("--prune needs everything in ONE request and the API accepts at most 50 documents per request: use `agentic_enterprise_rag ingest --prune` instead")
BATCH = 50 if prune else 20                             # the API accepts at most 50 documents per request
totals = {"new": 0, "updated": 0, "unchanged": 0, "removed": 0}
for i in range(0, len(docs), BATCH):
    batch = docs[i:i + BATCH]
    body = {"documents": [{"source": d.source, "text": d.text, "title": d.title, "access": d.access} for d in batch],
            "prune": prune}
    r = requests.post(f"{URL}/v1/documents", json=body, headers={"Authorization": f"Bearer {KEY}"}, timeout=300)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code}: {r.text[:300]}")
    for k in totals:
        totals[k] += r.json()[k]
    print(f"batch {i // BATCH + 1}: {r.json()['summary']}")
print("done:", totals)
