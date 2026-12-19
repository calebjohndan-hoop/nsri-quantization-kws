import json, glob, os, sys, statistics as st
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results", "runs")
hw = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "results", "hw_cells.json")))
runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, "b*_s*.json")))]
by = {}
for r in runs: by.setdefault(r["bits"], []).append(r)
def ms(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else float("nan"))
base = ms([r["test_acc"] for r in by[32]])[0] if 32 in by else None
cells8 = hw["gate_W8"]["total"]; lut8 = hw["lut4_W8"]["total"]
bytes8 = by[8][0]["storage"]["total_bytes"] if 8 in by else None
rows = ["| bits | seeds | test acc % (mean ± sd) | Δ vs 32-bit (pp) | acc pass (≥ -2pp) | MAC cells (gate) | cells vs 8-bit | hw pass (≥50% less) | LUT4 cells (check) | weight+other bytes | bytes vs 8-bit | both pass |", "|" + "---|" * 12]
for b in (32, 8, 4, 2):
    if b not in by: rows.append(f"| {b} | 0 | not run / not achieved |" + " |" * 9); continue
    m, s = ms([r["test_acc"] for r in by[b]]); n = len(by[b])
    d = m - base; accp = d >= -2.0
    by_bytes = by[b][0]["storage"]["total_bytes"]
    if b == 32: cells = lut = "n/a (float ref)"; red = hwp = bp = both = "n/a"
    else:
        c = hw[f"gate_W{b}"]["total"]; l = hw[f"lut4_W{b}"]["total"]
        red_v = 100 * (1 - c / cells8); hwp_v = (red_v >= 50) if b != 8 else None
        cells, lut, red = c, l, f"{-red_v:.1f}%" if b != 8 else "reference"
        hwp = "n/a (reference)" if b == 8 else ("yes" if hwp_v else "no")
        both = "n/a (reference)" if b == 8 else ("YES" if (accp and hwp_v) else "no")
    bp = f"{100 * (by_bytes / bytes8 - 1):.1f}%" if bytes8 and b != 32 else "n/a"
    rows.append(f"| {b} | {n} | {m:.2f} ± {s:.2f} | {d:+.2f} | {'yes' if accp else 'no'} | {cells} | {red} | {hwp} | {lut} | {by_bytes:.0f} | {bp} | {both} |")
open(os.path.join(root, "..", "results_table.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
for b in sorted(by): print(b, [round(r["test_acc"], 2) for r in by[b]])
