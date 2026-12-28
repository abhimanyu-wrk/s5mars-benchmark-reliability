"""Control for the number of sols -> derived/tab_even.tex, from s5mars_overlap_runs.csv and stored bootstrap intervals
(figures/data/even_intervals.json). Prints whether the table equals the one in the paper (reference/tab_even.tex)."""
import csv, json, math, os
from statistics import mean, stdev
from scipy.stats import t as T
R = os.path.dirname(os.path.abspath(__file__)); S = ("42", "123", "2024", "7", "99")
D = {(r["training_list"], r["seed"], r["test_images"]): r for r in csv.DictReader(open(f"{R}/s5mars_overlap_runs.csv")) if r["model"] == "YOLO11m-seg"}
B = json.load(open(f"{R}/figures/data/even_intervals.json"))
f = lambda x: ("$+" if round(x, 1) >= 0 else "$-") + "%.1f$" % abs(x)
name = lambda l, n: l if l == "clean" else l + n
def cell(a, b, col, key):      # per seed the mean over the halves; list 2 is scored on half 1 and list 1 on half 2
    d = [mean(float(D[name(a, n), s, h][col]) - float(D[name(b, n), s, h][col]) for h, n in (("h1", "2"), ("h2", "1"))) for s in S]
    m, e = mean(d), T.ppf(.975, len(d) - 1) * stdev(d) / math.sqrt(len(d)); q = B.get(f"{a}-{b}|{key}")
    return f"{f(m)} ({f(m - e)}, {f(m + e)}) & " + ("(%s, %s)" % tuple(map(f, q)) if q else "--")
rows = [("Class-mean AP", "mask_AP", "class mean"), (r"\quad without \emph{hole}", "mask_AP_without_hole", "without hole"),
        (r"\quad natural classes (six)", "mask_AP_six_frequent", "natural terrain (six frequent)"), (r"\quad \emph{Trace}", "mask_AP[trace]", None), (r"\quad \emph{Hole}", "mask_AP[hole]", None)]
new = [f"{l} & {cell('even', 'clean', c, k)} & {cell('seen', 'even', c, k)} \\\\" for l, c, k in rows]
ref = open(f"{R}/reference/tab_even.tex", encoding="utf-8").read().split("\n"); i = next(k for k, x in enumerate(ref) if x.startswith("Class-mean AP"))
print("table equal to the one in the paper:", new == ref[i:i + 5])
os.makedirs(f"{R}/derived", exist_ok=True); open(f"{R}/derived/tab_even.tex", "w", encoding="utf-8", newline="\n").write("\n".join(ref[:i] + new + ref[i + 5:]))
