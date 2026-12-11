"""Set/check distribution versions while preserving the fitted model version."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src/better_crf/_model"
PATTERNS = {
    "pyproject.toml": r'(?m)^(version\s*=\s*")[^"]+("\s*)$',
    "src/better_crf/__init__.py": r'(?m)^(__version__\s*=\s*")[^"]+("\s*)$',
    "README.md": r'(deployment package \*\*)[^*]+(\*\*)',
    "NOTICE.md": r'(The distribution version is )[^;]+(;)',
    "info/INTERFACE_PROTOCOL.md": r'(?m)^(Package )[^;]+(;)',
}


def normalise(value):
    if re.fullmatch(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)", value):
        value += ".0"
    if not re.fullmatch(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)", value):
        raise ValueError("Use a stable version such as 2.2.0 (2.2 is accepted as 2.2.0).")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?")
    parser.add_argument("--check", action="store_true", help="Check consistency without writing files.")
    args = parser.parse_args()
    current = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    version = normalise(args.version or current)
    if not args.check and args.version is None:
        parser.error("Provide a version, or use --check.")
    expected = {}
    for relative, pattern in PATTERNS.items():
        path = ROOT / relative
        original = path.read_text(encoding="utf-8")
        updated, count = re.subn(pattern, lambda match: match[1] + version + match[2], original)
        if count != 1:
            raise ValueError(f"Expected exactly one version marker in {relative}; found {count}.")
        expected[path] = updated
    path = MODEL / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["package_version"] = version
    metadata.pop("signature", None)
    metadata["signature"] = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    expected[path] = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    for relative, digest in metadata["checksums"].items():
        resource = (MODEL / relative).resolve()
        if not resource.is_relative_to(MODEL.resolve()):
            raise ValueError("Resource path escaped the model directory.")
        if hashlib.sha256(resource.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Fitted resource checksum mismatch: {relative}")
    if args.check:
        mismatches = [str(path.relative_to(ROOT)) for path, value in expected.items()
                      if path.read_text(encoding="utf-8") != value]
        if mismatches:
            raise SystemExit("Inconsistent release metadata: " + ", ".join(mismatches))
        print(f"Release {version}: versions/signature consistent; {len(metadata['checksums'])} fitted resources verified.")
        return
    for path, value in expected.items():
        if path.read_text(encoding="utf-8") != value:
            path.write_text(value, encoding="utf-8", newline="\n")
            print(path.relative_to(ROOT))
    print(f"Distribution {version}; fitted model remains {metadata['version']}.")


if __name__ == "__main__":
    main()
