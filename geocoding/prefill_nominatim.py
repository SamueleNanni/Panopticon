"""Fills cache/nominatim.json for every test name (two query styles). About 1 request per second.

    python prefill_nominatim.py
"""
from geolab import TESTSET, nominatim, save_nominatim

names = sorted(set(TESTSET.name))
for i, n in enumerate(names, 1):
    nominatim(f"{n}, Italia", italy_only=False, save=False)     # V2 style
    nominatim(n, italy_only=True, save=False)                   # restricted to Italy
    if i % 25 == 0:
        save_nominatim()
        print(f"{i}/{len(names)}", flush=True)
save_nominatim()
print("done", len(names))
