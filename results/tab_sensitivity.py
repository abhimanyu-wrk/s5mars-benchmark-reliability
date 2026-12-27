"""Table of contrasts under other cameras, minimum areas and void handling -> derived/tab_sensitivity.tex (from s5mars_sensitivity_*.csv)."""
import csv, math, os
from statistics import mean, stdev
from scipy.stats import t as T
R = os.path.dirname(os.path.abspath(__file__))
D = {}
for f in ('camera', 'size', 'void'):
    for r in csv.DictReader(open(f'{R}/s5mars_sensitivity_{f}.csv')):
        for m in ('class-mean', 'without hole'):
            D.setdefault((r['setting'], m), {}).setdefault(r['config'], {})[r['seed']] = float(r[m])
def welch(a, b):
    a, b = list(a.values()), list(b.values()); va, vb = stdev(a)**2/len(a), stdev(b)**2/len(b)
    se = math.sqrt(va+vb); df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)); h = T.ppf(.975, df)*se; d = mean(a)-mean(b)
    return d, d-h, d+h
S = lambda x: ('$+' if x >= 0 else '$-') + f'{abs(x):.2f}$'
CI = lambda d, l, h: f'{S(d)} ({S(l)}, {S(h)})'
rows = [('All test images', 'std:all:both'), ('Left Mastcam (258 images)', 'std:all:ML'), ('Right Mastcam (542 images)', 'std:all:MR'),
        ('Instances $\\geq100$ pixels', 'std:ge100:both'), ('Instances $\\geq549$ pixels', 'std:ge549:both'), ('Void-aware', 'void:all:both')]
C = [('Base+W', 'Base'), ('Base+M', 'Base'), ('Base+MW', 'Base+W'), ('Mask2Former', 'Base+W')]
o = [r'\begin{table}[ht]', r'\centering', r'\caption{Sensitivity of the contrasts to the camera, the minimum instance area (in pixels of the original image; smaller instances are ignored), and unlabeled areas. Differences in mask AP on the S5Mars test images in percentage points with Welch 95\% CIs. All values are exploratory and not corrected for multiple comparisons.}',
     r'\label{tab:sensitivity}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lcccc}', r'\hline\hline',
     ' & Weighting & Modules, default weights & Modules, given W & Model family \\\\', ' & ' + ' & '.join(f'{a} $-$ {b}' for a, b in C) + r' \\', r'\hline']
for m, h in (('class-mean', 'Class-mean AP'), ('without hole', r'AP without \emph{hole}')):
    o.append(rf'\textit{{{h}}} & & & & \\')
    for n, s in rows: o.append(rf'\quad {n} & ' + ' & '.join(CI(*welch(D[s, m][a], D[s, m][b])) for a, b in C) + r' \\')
o += [r'\hline\hline', r'\end{tabular}}', r'\end{table}']
os.makedirs(f'{R}/derived', exist_ok=True); open(f'{R}/derived/tab_sensitivity.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(o) + '\n'); print('\n'.join(o[10:-3]))
