#!/usr/bin/env python3
# Sanitise the public capstone notebook before committing it.
# Run from the repository root: python sanitize_public_notebook.py

import json
import re
import shutil
import tempfile
from pathlib import Path

NOTEBOOK = Path("notebooks/IT7207_Capstone.ipynb")
PLACEHOLDER = "YOUR_AWS_ACADEMY_BUCKET_NAME"

ARN_RE = re.compile(r"arn:aws:[^\s\"'`]+", re.IGNORECASE)
ACCESS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(aws_secret_access_key|secret_access_key|aws_session_token)"
    r"\s*[:=]\s*['\"][^'\"]+['\"]"
)
BUCKET_ASSIGNMENT_RE = re.compile(
    r"(?m)^\s*BUCKET_NAME\s*=\s*['\"]([^'\"]+)['\"]"
)


def walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from walk_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from walk_strings(item)


def scrub(value, bucket_names):
    if isinstance(value, str):
        for bucket in bucket_names:
            value = value.replace(bucket, PLACEHOLDER)
        value = ARN_RE.sub("[REDACTED_AWS_ARN]", value)
        value = ACCESS_KEY_RE.sub("[REDACTED_AWS_ACCESS_KEY]", value)
        value = SECRET_ASSIGNMENT_RE.sub(r"\1=[REDACTED_SECRET]", value)
        return value
    if isinstance(value, list):
        return [scrub(item, bucket_names) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item, bucket_names) for key, item in value.items()}
    return value


def main():
    if not NOTEBOOK.exists():
        raise SystemExit(f"Notebook not found: {NOTEBOOK}")

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    all_strings = list(walk_strings(notebook))
    bucket_names = {
        match
        for value in all_strings
        for match in BUCKET_ASSIGNMENT_RE.findall(value)
        if match != PLACEHOLDER
    }

    backup_dir = Path(tempfile.gettempdir()) / "it7207-security-backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / "IT7207_Capstone.ipynb.before-security-scrub"
    shutil.copy2(NOTEBOOK, backup_path)

    notebook = scrub(notebook, bucket_names)

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if PLACEHOLDER in source:
            source = re.sub(
                r'(?m)^(\s*)if not BUCKET_NAME:\s*\n\1\s*raise ValueError\("Set BUCKET_NAME before running AWS cells\."\)',
                lambda m: (
                    f'{m.group(1)}if BUCKET_NAME == "{PLACEHOLDER}":\n'
                    f'{m.group(1)}    raise ValueError("Set BUCKET_NAME to your approved AWS Academy sandbox bucket before running AWS cells.")'
                ),
                source,
            )
            cell["source"] = source.splitlines(keepends=True)

    serialized = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"

    if ARN_RE.search(serialized):
        raise SystemExit("An AWS ARN remains; notebook was not changed.")
    if ACCESS_KEY_RE.search(serialized):
        raise SystemExit("An AWS access-key pattern remains; notebook was not changed.")
    if SECRET_ASSIGNMENT_RE.search(serialized):
        raise SystemExit("A literal AWS secret/session-token assignment remains; notebook was not changed.")
    if any(bucket in serialized for bucket in bucket_names):
        raise SystemExit("A private bucket name remains; notebook was not changed.")

    NOTEBOOK.write_text(serialized, encoding="utf-8")
    print("Notebook security sanitisation completed.")
    print(f"Private bucket values replaced: {len(bucket_names)}")
    print(f"Backup saved outside the repository: {backup_path}")
    print("AWS ARNs and common access-key/secret patterns were checked.")


if __name__ == "__main__":
    main()
