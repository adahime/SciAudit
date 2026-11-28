#!/usr/bin/env python3
"""
Standalone Zero-Dependency Salted SHA-256 Commitment Verifier
Flagship Main-Journal Register (CNS-04 to CNS-34)

Prepared by: Xingyu Zhang · Independent Researcher · ORCID: 0009-0005-6181-7465
Schema     : SHA-256(Unified_ID | doi_lowercase | Artifact_Hash | Rule_Family | Salt_256bit_Hex)

Usage (single case):
  python verify_salted_commitment.py \
    --case-id CNS-04 \
    --doi "10.1126/..." \
    --artifact-hash "<commit_or_workbook_hash>" \
    --rule-family "<RULE_FAMILY>" \
    --salt "<64_hex_salt>" \
    --expected "<64_hex_commitment>"

Usage (batch verify reveal JSON against public register CSV):
  python verify_salted_commitment.py \
    --reveal-json PRIVATE_REVEAL_VAULT_NEVER_UPLOAD/CNS_31_EMBARGOED_REVEAL_KEYS_PRIVATE.json \
    --public-csv PUBLIC_UPLOAD_READY/01_CNS_34_Empirical_Register.csv
"""
import argparse
import csv
import hashlib
import json
import sys


def compute_commitment(case_id: str, doi: str, artifact_hash: str, rule_family: str, salt: str) -> str:
    preimage = f"{case_id.strip()} | {doi.strip().lower()} | {artifact_hash.strip()} | {rule_family.strip()} | {salt.strip()}"
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Verify salted SHA-256 commitments for CNS-04..CNS-34.")
    ap.add_argument("--case-id")
    ap.add_argument("--doi")
    ap.add_argument("--artifact-hash")
    ap.add_argument("--rule-family")
    ap.add_argument("--salt")
    ap.add_argument("--expected")
    ap.add_argument("--reveal-json")
    ap.add_argument("--public-csv")
    args = ap.parse_args()

    if args.reveal_json and args.public_csv:
        pub = {}
        with open(args.public_csv, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("Disclosure_Track") == "Embargoed_Salted_SHA256":
                    pub[row["Unified_ID"].strip()] = row["Open_Anchor_or_Salted_SHA256_64"].strip().lower()
        rev = json.loads(open(args.reveal_json, encoding="utf-8").read())
        items = rev.get("records", rev if isinstance(rev, list) else [])
        ok, fail = 0, 0
        for it in items:
            cid = it["unified_id"]
            got = compute_commitment(
                cid,
                it["doi"],
                it["artifact_hash"],
                it["rule_family"],
                it["salt_256bit_hex"],
            )
            exp = pub.get(cid, "")
            if got == exp and len(got) == 64:
                ok += 1
            else:
                fail += 1
                print(f"[MISMATCH] {cid}: got={got} expected={exp}")
        print(f"BATCH VERIFICATION RESULT: {ok}/{len(pub)} PASSED (mismatches={fail})")
        sys.exit(0 if fail == 0 and ok == len(pub) else 1)

    if not all([args.case_id, args.doi, args.artifact_hash, args.rule_family, args.salt, args.expected]):
        ap.error("Provide either (--reveal-json & --public-csv) or all 6 single-case fields.")
    got = compute_commitment(args.case_id, args.doi, args.artifact_hash, args.rule_family, args.salt)
    match = (got == args.expected.strip().lower())
    print(f"Computed : {got}")
    print(f"Expected : {args.expected.strip().lower()}")
    print(f"Verified : {match}")
    sys.exit(0 if match else 1)


if __name__ == "__main__":
    main()
