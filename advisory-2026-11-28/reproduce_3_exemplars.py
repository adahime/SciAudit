#!/usr/bin/env python3
"""
Standalone Zero-Dependency Numerical & Code Verification Script
for the Three Open Flagship Main-Journal Benchmarks (CNS-01, CNS-02, CNS-03).

Prepared by: Xingyu Zhang · Independent Researcher · ORCID: 0009-0005-6181-7465
Repository : https://github.com/adahime/SciAudit
Archive    : https://doi.org/10.5281/zenodo.24581040

Usage:
  python reproduce_3_exemplars.py --case CNS-01 --repo ./covid19_npi_china
  python reproduce_3_exemplars.py --case CNS-02 --repo ./cvdsba
  python reproduce_3_exemplars.py --case CNS-03 --repo ./rivermethaneflux
"""
import argparse
import csv
import math
import pathlib


def avg_ranks(vals):
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[idx[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = avg_ranks(x), avg_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy)


def r_order_desc(vals):
    return [i + 1 for i in sorted(range(len(vals)), key=lambda i: (-vals[i], i))]


def verify_cns01(repo: pathlib.Path):
    print("=== CNS-01 | Science (2020) 10.1126/science.abb4218 | covid19_npi_china ===")
    fm = (repo / "code/fit_mobility_models.R").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (46, 80, 81, 82, 107):
        print(f"  fit_mobility_models.R L{ln:03d}: {fm[ln-1]}")
    ms = (repo / "code/model_selection.R").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (101, 102, 120, 124, 136, 137):
        print(f"  model_selection.R     L{ln:03d}: {ms[ln-1]}")
    rows = list(csv.DictReader((repo / "data/combined_data_china.csv").open(encoding="utf-8", errors="replace")))
    rows = [r for r in rows if r.get("PROV") != "Hubei"]
    mob_by_prov = {
        r["PROV"]: float(r["MOB"])
        for r in rows
        if r["DATE"][:10] == "2020-01-22" and r.get("MOB") not in ("", "NA", None)
    }
    dates = sorted({r["DATE"][:10] for r in rows if "2020-01-05" <= r["DATE"][:10] <= "2020-02-04"})
    diffs = []
    for dt in dates:
        sub = [
            r for r in rows
            if r["DATE"][:10] == dt
            and r["PROV"] in mob_by_prov
            and r.get("CASES_CUMULATIVE") not in ("", "NA", None)
        ]
        if len(sub) < 5:
            continue
        cum = [float(r["CASES_CUMULATIVE"]) for r in sub]
        mob = [mob_by_prov[r["PROV"]] for r in sub]
        if len(set(cum)) < 2 or len(set(mob)) < 2:
            continue
        rt = spearman(cum, mob)
        rb = spearman(r_order_desc(cum), r_order_desc(mob))
        diffs.append((dt, len(sub), rt, rb, abs(rt - rb)))
    print(f"\n  Numerical replication across {len(diffs)} valid dates (N=27 non-Hubei provinces):")
    print(f"    mean |delta rho| = {sum(x[4] for x in diffs)/len(diffs):.4f}")
    print(f"    max  |delta rho| = {max(x[4] for x in diffs):.4f}")
    for dt, n, rt, rb, d in diffs:
        if dt in ("2020-01-19", "2020-01-20", "2020-01-21", "2020-01-22", "2020-02-01"):
            print(f"    {dt} (N={n}): true_rho={rt:+.4f} vs buggy_order_rho={rb:+.4f} (|delta|={d:.4f})")


def verify_cns02(repo: pathlib.Path):
    print("=== CNS-02 | Cell (2020) 10.1016/j.cell.2020.05.032 | cvdsba ===")
    ls = (repo / "RF_roc_fortest19_20200425.Rmd").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (117, 120, 128, 129, 145, 147, 192, 199, 244, 246, 247, 268, 269, 270, 289):
        print(f"  RF_roc_fortest19_20200425.Rmd L{ln:03d}: {ls[ln-1]}")


def verify_cns03(repo: pathlib.Path):
    print("=== CNS-03 | Nature (2023) 10.1038/s41586-023-06344-6 | rivermethaneflux ===")
    f3 = (repo / "code/main analysis/3_CH4_model_tuning.R").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (225, 269, 302):
        print(f"  3_CH4_model_tuning.R          L{ln:03d}: {f3[ln-1]}")
    f4 = (repo / "code/main analysis/4_CH4_model_predict.R").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (112, 140, 153, 202, 203):
        print(f"  4_CH4_model_predict.R         L{ln:03d}: {f4[ln-1]}")
    f5 = (repo / "code/main analysis/5_CH4_upscaling.R").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (92, 93, 554, 566):
        print(f"  5_CH4_upscaling.R             L{ln:03d}: {f5[ln-1]}")
    f6 = (repo / "code/main analysis/6_CH4_upscaling_uncertainty.R").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in (784, 813):
        print(f"  6_CH4_upscaling_uncertainty.R L{ln:03d}: {f6[ln-1]}")
    print("\n  Mathematical identity check at zero log-space uncertainty (se_log = 0.0):")
    print(f"    exp(0.0) - 0.1 = {math.exp(0.0) - 0.1:.4f} (non-zero SE floor despite zero uncertainty)")


def main():
    ap = argparse.ArgumentParser(description="Verify CNS-01, CNS-02, or CNS-03 locally.")
    ap.add_argument("--case", required=True, choices=["CNS-01", "CNS-02", "CNS-03"])
    ap.add_argument("--repo", required=True, help="Path to local git clone of the target repository.")
    args = ap.parse_args()
    repo = pathlib.Path(args.repo)
    if args.case == "CNS-01":
        verify_cns01(repo)
    elif args.case == "CNS-02":
        verify_cns02(repo)
    else:
        verify_cns03(repo)


if __name__ == "__main__":
    main()
