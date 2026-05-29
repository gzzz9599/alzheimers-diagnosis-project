# verify_aal90.py — check coordinate/network coverage
import pandas as pd, numpy as np, re
from pathlib import Path

# 1. AAL90 文件中的实际脑区
aal = pd.read_excel(Path(r'D:\2026课设（zb）\资料\AAL90_region_info.xls'), engine='xlrd')
actual = []
for i in range(1, 91):
    actual.append(str(aal.iloc[i, 3]).strip())
print(f'AAL90 regions: {len(actual)}')

# 2. app.py 中的坐标和网络
app = Path(r'D:\2026课设（zb）\资料\test\app.py').read_text(encoding='utf-8')

# coordinates
coord_pat = re.compile(r"'([A-Za-z.]+)':\s*\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)")
coords = set(m.group(1) for m in coord_pat.finditer(app))
print(f'Coordinates: {len(coords)} regions')

# network
net_pat = re.compile(r"'([A-Za-z.]+)':\s*\('(\w+)',\s*'#[A-Fa-f0-9]+'\)")
nets = set()
for m in net_pat.finditer(app):
    nets.add(m.group(1))
print(f'Network map: {len(nets)} regions')

# coverage check
missing_c = set(actual) - coords
missing_n = set(actual) - nets
extra_c = coords - set(actual)
extra_n = nets - set(actual)

if missing_c:
    print(f'\nMISSING coordinates ({len(missing_c)}):')
    for r in sorted(missing_c):
        print(f'  {r}')
if extra_c:
    print(f'\nEXTRA coordinates ({len(extra_c)}): {sorted(extra_c)}')
if missing_n:
    print(f'\nMISSING networks ({len(missing_n)}):')
    for r in sorted(missing_n):
        print(f'  {r}')
if extra_n:
    print(f'\nEXTRA networks ({len(extra_n)}): {sorted(extra_n)}')

if not missing_c and not missing_n:
    print('\nAll 90 AAL90 regions covered in both coordinate and network maps.')
elif not missing_c:
    print(f'\nAll {len(actual)} regions have coordinates.')
