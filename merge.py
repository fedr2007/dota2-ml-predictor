import pandas as pd
import glob
import os

folder = 'replays'

files = glob.glob(os.path.join(folder, '*_dataset.csv'))
print(f"Files found: {len(files)}")

if len(files) == 0:
    print("No files found! Check the folder path.")
    exit()

dfs = []
errors = 0
for i, f in enumerate(files):
    if i % 100 == 0:
        print(f"[{i}/{len(files)}] {os.path.basename(f)}")
    try:
        dfs.append(pd.read_csv(f))
    except Exception as e:
        print(f"  ERROR: {os.path.basename(f)} -> {e}")
        errors += 1

print("Merging...")
full = pd.concat(dfs, ignore_index=True)
print(f"Total rows: {len(full):,}")
print(f"Matches:    {full['match_id'].nunique():,}")
print(f"Errors:     {errors}")

out = os.path.join(folder, 'full_dataset.csv')
full.to_csv(out, index=False)
print(f"Saved to {out}")
