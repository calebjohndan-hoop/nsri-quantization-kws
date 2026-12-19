import re, json, sys
out = {}
for flow in ("gate", "lut4"):
    for W in (8, 4, 2):
        txt = open(f"../results/yosys/{flow}_W{W}.log").read()
        block = txt.split("=== mac ===")[-1]
        total = int(re.search(r"^\s+(\d+)\s+cells\s*$", block, re.M).group(1))
        types = {m.group(2): int(m.group(1)) for m in re.finditer(r"^\s+(\d+)\s+(\$\S+|\\\S+)\s*$", block, re.M)}
        assert sum(types.values()) == total, (flow, W, total, types)
        out[f"{flow}_W{W}"] = {"total": total, "types": types}
json.dump(out, open("../results/hw_cells.json", "w"), indent=1)
for k, v in out.items():
    print(k, v["total"], v["types"])
