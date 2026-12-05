"""Summarise results.jsonl: median seconds and memory per case and engine, and the ratios.

    python3 report.py DIR/results.jsonl [--markdown]
"""

import json
import statistics
import sys
from collections import defaultdict

ORDER = ["zzrips-rips", "zzrips-rips-noshortcuts", "zzrips", "gudhi", "fzz", "dionysus"]


def main() -> None:
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
    by = defaultdict(list)
    info = {}
    for r in rows:
        if r.get("engine") == "simplices":
            info[r["case"]] = {"error": r["error"]}
            continue
        by[(r["case"], r["engine"])].append(r)
        info.setdefault(r["case"], {"simplices": r.get("simplices")})
    engines = [e for e in ORDER if any(k[1] == e for k in by)]
    head = ["case", "simplices"] + [f"{e} s" for e in engines] + [f"{e} MiB" for e in engines] + ["identical"]
    print(" | ".join(head))
    print(" | ".join("---" for _ in head))
    for case in dict.fromkeys(r["case"] for r in rows):
        cells, mems, same, ran = [], [], True, False
        for e in engines:
            rs = by.get((case, e), [])
            ok = [r for r in rs if "error" not in r]
            if ok:
                cells.append(f"{statistics.median(r['seconds'] for r in ok):.3g}")
                mems.append(f"{statistics.median(r['net_mib'] for r in ok):.4g}")
                same &= all(r.get("identical") in (True, None) for r in ok)
                ran = True
            elif rs:
                err = rs[0]["error"]
                cells.append("> limit" if err == "timeout" else err[:12]); mems.append("–")
            else:
                cells.append(""); mems.append("")
        n = info.get(case, {}).get("simplices")
        print(" | ".join([case, f"{n:,}" if n else info.get(case, {}).get("error", "")[:20]] + cells + mems
                         + ["–" if not ran else "yes" if same else "NO"]))


if __name__ == "__main__":
    main()
