#!/usr/bin/env python3
"""summarize.py: medians of the application runs written by run_apps.sh, in the shape of the
paper's tables.

Usage:   python3 reproduce/summarize.py <out_dir>

Reads    <out_dir>/logs/<config>_r<k>.log
Writes   <out_dir>/runs.csv     one row per run, every parsed quantity (NOT_FOUND if absent)
         <out_dir>/summary.md   the tables printed below
Exit status 1 if a run did not complete or a quantity is missing.
"""
import csv
import glob
import os
import re
import statistics
import sys

HEAT = [
    ("sim_ms", r"GPU simulation:\s+([\d.]+) ms"),
    ("pcg_ms", r"PCG solve:\s+([\d.]+) ms"),
    ("cg_iters", r"Total CG iterations:\s+(\d+)"),
    ("T_min", r"Final temperature: \[([-\d.]+), [-\d.]+\]"),
    ("T_max", r"Final temperature: \[[-\d.]+, ([-\d.]+)\]"),
    ("prep_ms", r"Preprocessing \(reorder\+EHYB\):\s+([\d.]+) ms"),
]
CFD = [
    ("sim_ms", r"GPU simulation time:\s+([\d.]+) ms"),
    ("asm_ms", r"Assembly:\s+([\d.]+) ms total"),
    ("asm_calls", r"Assembly:\s+[\d.]+ ms total\s+\((\d+) calls\)"),
    ("bicg_ms", r"BiCGSTAB:\s+([\d.]+) ms total"),
    ("pres_ms", r"Pressure:\s+([\d.]+) ms total"),
    ("bicg_iters", r"Total BiCGSTAB iters:\s+(\d+)"),
    ("u_max", r"Final \|u\|_max = ([\d.]+)"),
]
COMMON = [
    ("device_uuid", r"R3 device: (\S+)"),
    ("cusparse_config", r"R3 cuSPARSE config: (\S+)"),
]


def is_cfd(config):
    return config.startswith("cfd_")


def parse(path):
    text = open(path, errors="replace").read()
    name = os.path.basename(path)[:-4]
    m = re.match(r"(.+)_r(\d+)$", name)
    config, rep = (m.group(1), int(m.group(2))) if m else (name, 0)
    row = {"config": config, "rep": rep}
    for key, rx in COMMON + (CFD if is_cfd(config) else HEAT):
        mm = re.search(rx, text)
        row[key] = mm.group(1) if mm else "NOT_FOUND"
    row["completed"] = "yes" if "SIMULATION COMPLETE" in text else "NO"
    return row


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def med(rows, key, per=None, scale=1.0):
    v = []
    for r in rows:
        a = f(r.get(key))
        b = f(r.get(per)) if per else 1.0
        if a is None or not b:
            return None
        v.append(a / b * scale)
    return statistics.median(v) if v else None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else None
    if not out or not os.path.isdir(os.path.join(out, "logs")):
        print(__doc__)
        return 2
    rows = [parse(p) for p in sorted(glob.glob(os.path.join(out, "logs", "*_r*.log")))]
    if not rows:
        print("no logs in %s/logs" % out)
        return 2
    keys = ["config", "rep", "completed"] + [k for k, _ in COMMON] + \
        sorted({k for k, _ in HEAT + CFD}, key=lambda k: [x for x, _ in HEAT + CFD].index(k))
    with open(os.path.join(out, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)

    R = {}
    for r in rows:
        R.setdefault(r["config"], []).append(r)
    bad = [r for r in rows if r["completed"] != "yes" or "NOT_FOUND" in r.values()]
    L = []

    def table(title, header, lines):
        if lines:
            L.extend(["## " + title, "", "| " + " | ".join(header) + " |",
                      "|" + "---|" * len(header)] + lines + [""])

    def ratio(a, b):
        return "%.2fx" % (a / b) if a is not None and b else "--"

    def fmt(x, spec, div=1.0):
        return spec % (x / div) if x is not None else "--"

    # all configurations
    lines = []
    for c in sorted(R):
        rs = R[c]
        sim = [f(r["sim_ms"]) for r in rs]
        rng = "[%.1f, %.1f]" % (min(sim), max(sim)) if None not in sim else "--"
        if is_cfd(c):
            us = med(rs, "bicg_ms", "bicg_iters", 1e3)
            it = med(rs, "bicg_iters")
            extra = "assembly %s ms/call, pressure %s ms, |u|max %s" % (
                fmt(med(rs, "asm_ms", "asm_calls"), "%.3f"), fmt(med(rs, "pres_ms"), "%.0f"),
                "/".join(sorted({r["u_max"] for r in rs})))
        else:
            us = med(rs, "pcg_ms", "cg_iters", 1e3)
            it = med(rs, "cg_iters")
            extra = "T [%s, %s]" % ("/".join(sorted({r["T_min"] for r in rs})),
                                    "/".join(sorted({r["T_max"] for r in rs})))
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (
            c, len(rs), fmt(med(rs, "sim_ms"), "%.1f"), rng, fmt(us, "%.3f"), fmt(it, "%.0f"),
            "/".join(sorted({r["cusparse_config"] for r in rs})), extra))
    table("All configurations (median of the runs)",
          ["config", "runs", "simulation ms", "[min, max]", "us per solver iteration",
           "solver iterations", "cuSPARSE setting", "result"], lines)

    # heat transfer table
    if "heat_ehyb_auxpre" in R:
        e = med(R["heat_ehyb_auxpre"], "sim_ms")
        lines = []
        for label, c in (("EHYB", "heat_ehyb_auxpre"), ("cuSPARSE CSR ALG1, preprocessed", "heat_csr_alg1pre"),
                         ("cuSPARSE CSR ALG2, preprocessed", "heat_csr_alg2pre"),
                         ("cuSPARSE CSR default", "heat_csr_default")):
            if c in R:
                t = med(R[c], "sim_ms")
                lines.append("| %s | %s | %s | %s | %s |" % (
                    label, fmt(t, "%.0f"), fmt(t / 200 if t is not None else None, "%.2f"),
                    fmt(med(R[c], "pcg_ms", "cg_iters", 1e3), "%.1f"), ratio(t, e)))
        table("Heat transfer, 200 steps", ["", "simulation ms", "ms per step", "us per CG iteration",
                                           "time / EHYB"], lines)

    # CFD table
    if "cfd_ehyb_auxpre" in R and "cfd_csr_alg1pre" in R:
        a, b = R["cfd_ehyb_auxpre"], R["cfd_csr_alg1pre"]
        lines = []
        for label, k in (("Matrix update", "asm_ms"), ("BiCGSTAB", "bicg_ms"), ("Pressure", "pres_ms"),
                         ("Total", "sim_ms")):
            x, y = med(a, k), med(b, k)
            lines.append("| %s | %s | %s | %s |" % (label, fmt(x, "%.2f", 4000), fmt(y, "%.2f", 4000), ratio(y, x)))
        table("CFD, 4000 steps, matrix update every 5 steps (ms per step)",
              ["", "EHYB", "cuSPARSE CSR ALG1, preprocessed", "cuSPARSE / EHYB"], lines)
    lines = []
    for ka, ce, cc in ((5, "cfd_ehyb", "cfd_csr_alg1pre"), (2, "cfd_ka2_ehyb", "cfd_ka2_csr_alg1pre"),
                       (1, "cfd_ka1_ehyb", "cfd_ka1_csr_alg1pre")):
        if ce in R and cc in R:
            x, y = med(R[ce], "sim_ms"), med(R[cc], "sim_ms")
            lines.append("| kA = %d (%s updates) | %s | %s | %s |" % (
                ka, fmt(med(R[ce], "asm_calls"), "%.0f"), fmt(x, "%.2f", 1e3), fmt(y, "%.2f", 1e3), ratio(y, x)))
    table("CFD simulation time (s) by matrix-update interval",
          ["", "EHYB", "cuSPARSE CSR ALG1, preprocessed", "cuSPARSE / EHYB"], lines)

    # comparison with Ginkgo
    lines = []
    he = med(R["gko_ehyb_f1"], "sim_ms") if "gko_ehyb_f1" in R else None
    ce = med(R["cfd_ehyb_cf1"], "sim_ms") if "cfd_ehyb_cf1" in R else None
    for label, hc, cc in (("EHYB, own solver", "gko_ehyb_f1", "cfd_ehyb_cf1"),
                          ("cuSPARSE CSR ALG1 (preprocessed), own solver", "gko_csr_alg1pre_f1",
                           "cfd_csr_alg1pre_cf1"),
                          ("Ginkgo solver, CSR, default strategy", None, "cfd_gko_csr"),
                          ("Ginkgo solver, CSR, classical strategy", "gko_ginkgo_csr", "cfd_gko_csr_classical"),
                          ("Ginkgo solver, SELL-P", "gko_ginkgo_sellp", None)):
        cells = []
        if hc in R:
            t = med(R[hc], "sim_ms")
            cells += [fmt(t, "%.0f"), fmt(med(R[hc], "pcg_ms", "cg_iters", 1e3), "%.1f"), ratio(t, he)]
        else:
            cells += ["--"] * 3
        if cc in R:
            t = med(R[cc], "sim_ms")
            cells += [fmt(t, "%.2f", 1e3), fmt(med(R[cc], "bicg_ms", "bicg_iters", 1e3), "%.1f"), ratio(t, ce)]
        else:
            cells += ["--"] * 3
        if hc in R or cc in R:
            lines.append("| %s | %s |" % (label, " | ".join(cells)))
    table("Comparison with Ginkgo (convergence tested in every iteration)",
          ["", "heat ms", "heat us/iteration", "heat time / EHYB", "CFD s", "CFD us/iteration",
           "CFD time / EHYB"], lines)

    if bad:
        L.append("## Problems")
        L.append("")
        for r in bad:
            L.append("- %s_r%d: completed=%s, missing: %s" % (
                r["config"], r["rep"], r["completed"],
                ", ".join(k for k, v in r.items() if v == "NOT_FOUND") or "none"))
        L.append("")
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
