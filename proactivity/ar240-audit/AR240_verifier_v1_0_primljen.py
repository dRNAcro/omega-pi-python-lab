#!/usr/bin/env python3
"""
AR236 / AR238 SB-1/SB-2 hash verifier.
Integrity only, no REF binding.

Usage:
python AR236_SB01_SB02_sha256_verify.py \
    manifest.yaml --root /path/to/artifacts

Requires PyYAML for YAML.
JSON uses Python standard library.
"""

import argparse
import hashlib
import hmac
import json
import re
import sys

from pathlib import Path

HEX64 = re.compile(r"^[0-9a-f]{64}$")
COMPONENTS = ("C", "R", "E", "A")


def fail(code, detail):
    print(f"{code}: {detail}")
    return False


def unique_mapping(loader, node):
    result = {}

    for knode, vnode in node.value:
        key = loader.construct_object(knode, deep=True)

        if key in result:
            raise ValueError(
                f"Duplicate YAML key: {key}"
            )

        result[key] = loader.construct_object(
            vnode, deep=True
        )

    return result


def load_manifest(path):

    if path.suffix.lower() == ".json":

        def reject_duplicate(pairs):
            result = {}

            for k, v in pairs:
                if k in result:
                    raise ValueError(
                        f"Duplicate JSON key: {k}"
                    )
                result[k] = v

            return result

        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate
        )

    if path.suffix.lower() in (".yaml", ".yml"):

        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "Application requires PyYAML for YAML "
                "(pip install pyyaml)"
            ) from exc

        class StrictSafeLoader(yaml.SafeLoader):
            pass

        StrictSafeLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
            unique_mapping
        )

        return yaml.load(
            path.read_text(encoding="utf-8"),
            Loader=StrictSafeLoader
        )

    raise ValueError(
        "Manifest extension must be .yaml, .yml, or .json"
    )


def digest_file(path):

    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def verify(manifest, root):

    if (
        not isinstance(manifest, dict)
        or manifest.get(
            "hash_contract", {}
        ).get("algorithm") != "SHA-256"
    ):
        return fail(
            "MANIFEST_INVALID",
            "Expected AR236 manifest "
            "with SHA-256 hash_contract"
        )

    sb1 = manifest.get("SB01", {})
    sb2 = manifest.get("SB02", {})

    artifacts = sb1.get("artifacts", [])
    functions = sb2.get("function_map", {})

    if (
        not isinstance(artifacts, list)
        or not isinstance(functions, dict)
    ):
        return fail(
            "MANIFEST_INVALID",
            "SB01.artifacts and "
            "SB02.function_map required"
        )

    errors = 0
    ids = set()
    paths = set()
    entries = []

    # SB-1: Referentni artefakti

    for data in artifacts:

        entries.append((
            data.get("artifact_id"),
            data.get("path"),
            data.get("expected_size_bytes"),
            data.get("expected_sha256"),
            data.get("reference_hash_source")
        ))

        aid = data.get("artifact_id")

        if (
            aid in ids
            or not isinstance(aid, str)
            or not aid
        ):
            errors += 1
            fail("DUPLICATE_ID", repr(aid))

        ids.add(aid)

    required = {
        "SB01-SPEC",
        "SB01-SOURCE",
        "SB01-RUNTIME"
    }

    if not required.issubset(ids):
        errors += 1
        fail(
            "MANIFEST_INCOMPLETE",
            "SB01 basic artifacts missing"
        )

    # SB-2: REF funkcije C/R/E/A

    if set(functions) != set(COMPONENTS):

        errors += 1
        fail(
            "FUNCTION_MAP_INCOMPLETE",
            "C,R,E,A required"
        )

    else:

        for name in COMPONENTS:

            item = functions[name]

            if not isinstance(item, dict):
                errors += 1
                fail("FUNCTION_MAP_INVALID", name)
                continue

            ref = item.get("source_artifact_id")

            if ref not in ids:
                errors += 1
                fail("SOURCE_ARTIFACT_UNBOUND", name)

            required_fields = (
                "source_file_path",
                "function_symbol",
                "input_signature",
                "output_signature",
                "semantic_reference"
            )

            for field in required_fields:

                if (
                    not isinstance(item.get(field), str)
                    or item[field] in (
                        "",
                        "REQUIRED",
                        "UNKNOWN"
                    )
                ):
                    errors += 1
                    fail(
                        "FUNCTION_METADATA_MISSING",
                        f"{name}.{field}"
                    )

            if item.get("source_function_found") is not True:
                errors += 1
                fail(
                    "SOURCE_FUNCTION_NOT_VERIFIED",
                    name
                )

            entries.append((
                f"SB02-{name}",
                item.get("evidence_file"),
                item.get("evidence_size_bytes"),
                item.get("evidence_expected_sha256"),
                item.get("reference_hash_source")
            ))

    # Provjera datoteka

    for aid, rel, size, expected, source in entries:

        if (
            not isinstance(rel, str)
            or rel in ("", "REQUIRED")
            or rel in paths
        ):
            errors += 1
            fail(
                "PATH_MISSING_OR_DUPLICATE",
                str(aid)
            )
            continue

        paths.add(rel)

        if type(size) is not int or size < 0:
            errors += 1
            fail(
                "REFERENCE_SIZE_MISSING",
                str(aid)
            )
            continue

        if (
            not isinstance(expected, str)
            or not HEX64.fullmatch(expected)
        ):
            errors += 1
            fail(
                "REFERENCE_HASH_MISSING",
                str(aid)
            )
            continue

        if (
            not isinstance(source, str)
            or source in (
                "",
                "REQUIRED",
                "REQUIRED_INDEPENDENT_PROVENANCE"
            )
        ):
            errors += 1
            fail(
                "REFERENCE_PROVENANCE_MISSING",
                str(aid)
            )
            continue

        try:

            target = (root / rel).resolve(strict=True)

            if (
                not target.is_relative_to(root)
                or not target.is_file()
            ):
                raise ValueError(
                    "path escapes root "
                    "or is not a regular file"
                )

            actual_size = target.stat().st_size

            if actual_size != size:

                errors += 1

                fail(
                    "SIZE_MISMATCH",
                    f"{aid}: {size} != {actual_size}"
                )

                continue

            actual = digest_file(target)

            if not hmac.compare_digest(
                expected, actual
            ):
                errors += 1

                fail(
                    "HASH_MISMATCH",
                    f"{aid}: expected={expected} "
                    f"actual={actual}"
                )

                continue

            print(
                f"PASS {aid} SHA256={actual}"
            )

        except FileNotFoundError:

            errors += 1
            fail("MISSING", str(aid))

        except (OSError, ValueError) as exc:

            errors += 1

            fail(
                "FILE_ERROR",
                f"{aid}: {exc}"
            )

    # Završna integritetska presuda

    if errors:

        print(
            f"INTEGRITY_NOT_VERIFIED: "
            f"{errors} issue(s) / "
            "REPLAY NOT_AUTHORIZED"
        )

        return False

    print(
        "INTEGRITY_PASS for declared files; "
        "REF_BINDING NOT_ESTABLISHED"
    )

    return True


def main():

    ap = argparse.ArgumentParser(
        description=(
            "SB-1/SB-2 SHA-256 "
            "fail-closed verifier"
        )
    )

    ap.add_argument(
        "manifest",
        type=Path
    )

    ap.add_argument(
        "--root",
        type=Path,
        default=Path(".")
    )

    args = ap.parse_args()

    try:

        root = args.root.resolve(strict=True)

        if not root.is_dir():
            raise ValueError(
                "root must be a directory"
            )

        data = load_manifest(args.manifest)

        return 0 if verify(data, root) else 1

    except (
        OSError,
        ValueError,
        RuntimeError
    ) as exc:

        print(
            f"BLOCKED: {exc}",
            file=sys.stderr
        )

        return 2


if __name__ == "__main__":
    sys.exit(main())
