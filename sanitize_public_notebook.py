#!/usr/bin/env python3
"""
Sanitize AWS identifiers from the public IT7207 capstone notebook.

Run from the repository root:
    python sanitize_public_notebook.py

The script:
- backs up the notebook outside the repository;
- replaces the BUCKET_NAME value with a safe placeholder;
- redacts AWS resource ARNs in notebook source and cell outputs;
- preserves scientific outputs and metrics;
- checks for common AWS access-key patterns before saving.
"""

import json
import re
import shutil
import tempfile
from pathlib import Path

NOTEBOOK = Path("notebooks/IT7207_Capstone.ipynb")
PLACEHOLDER = "YOUR_AWS_ACADEMY_BUCKET_NAME"

ARN_RE = re.compile(r"arn:aws:[^\s\"'`]+", re.IGNORECASE)
ACCESS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(aws_secret_access_key|secret_access_key|aws_session_token)\s*[:=]\s*['\"][^'\"]+['\"]"
)

counts = {"bucket_values": 0, "arns": 0}
if not NOTEBOOK.exists():
    raise SystemExit(f"Notebook not found: {NOTEBOOK}")

backup_dir = Path(tempfile.gettempdir()) / "it7207-security-backups"
backup_dir.mkdir(parents=True, exist_ok=True)
backup_path = backup_dir / "IT7207_Capstone.ipynb.before-security-scrub"
shutil.copy2(NOTEBOOK, backup_path)

notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

def scrub(value):
    if isinstance(value, str):
        # Replace the configured bucket assignment wherever it appears.
        def replace_bucket(match):
            counts["bucket_values"] += 1
            return f'{match.group(1)}"{PLACEHOLDER}"'

        value = re.sub(
            r'(?m)^(\s*BUCKET_NAME\s*=\s*)["\'][^"\']+["\']',
            replace_bucket,
            value,
        )

        value = ARN_RE.sub(
            lambda _m: (
                counts.__setitem__("arns", counts["arns"] + 1)
                or "[REDACTED_AWS_RESOURCE_ARN]"
            ),
            value,
        )
        return value

    if isinstance(value, list):
        return [scrub(item) for item in value]

    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}

    return value

notebook = scrub(notebook)

# Make the placeholder fail clearly rather than attempting an AWS call.
for cell in notebook.get("cells", []):
    if cell.get("cell_type") != "code":
        continue
    source = "".join(cell.get("source", []))
    if "BUCKET_NAME" in source and PLACEHOLDER in source:
        source = source.replace(
            'if not BUCKET_NAME:\n    raise ValueError("Set BUCKET_NAME before running AWS cells.")',
            'if BUCKET_NAME == "YOUR_AWS_ACADEMY_BUCKET_NAME":\n'
            '    raise ValueError("Set BUCKET_NAME to your approved AWS Academy sandbox bucket before running AWS cells.")',
        )
        cell["source"] = source.splitlines(keepends=True)

serialized = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"

# Do not save if a common AWS key or literal secret assignment remains.
if ACCESS_KEY_RE.search(serialized):
    raise SystemExit("An AWS access-key pattern remains; notebook was not changed.")
if SECRET_ASSIGNMENT_RE.search(serialized):
    raise SystemExit("A literal AWS secret/session-token assignment remains; notebook was not changed.")
if ARN_RE.search(serialized):
    raise SystemExit("An AWS ARN remains; notebook was not changed.")

NOTEBOOK.write_text(serialized, encoding="utf-8")

print("Notebook security scrub completed.")
print(f"Bucket assignments replaced: {counts['bucket_values']}")
print(f"AWS ARNs redacted: {counts['arns']}")
print(f"Backup saved outside the repository: {backup_path}")
print("Scientific outputs and model metrics were retained.")
print("Next: inspect the diff, then run a repository-wide secret scan.")
