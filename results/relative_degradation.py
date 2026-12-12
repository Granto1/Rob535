"""Calculate relative degradation from manuscript mAP values."""
import csv
from pathlib import Path
with (Path(__file__).parent / 'summary.csv').open() as f:
    print('model,motion_blur_degradation_pct,low_light_degradation_pct')
    for row in csv.DictReader(f):
        normal = float(row['normal_map'])
        blur = 100 * (1 - float(row['motion_blur_map']) / normal)
        low = 100 * (1 - float(row['low_light_map']) / normal)
        print(f"{row['model']},{blur:.2f},{low:.2f}")
