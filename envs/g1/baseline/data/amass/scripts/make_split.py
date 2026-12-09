"""Train/val split for the compact library, mirror-pair aware.

Split key = base clip name with '_mirror' stripped, so a base clip and its
mirror variant always land on the same side (otherwise near-duplicate leakage).
Hash-based (md5) for reproducibility independent of library ordering.
"""
import hashlib, json, sys
import torch

lib = torch.load('/data1/dev/unisupermimic_ws/data/lib/amass_full_v1.pt', map_location='cpu', weights_only=False)
names = lib['names'] if isinstance(lib, dict) else lib[0]
print('clips', len(names))

def base_name(n):
    return n[:-len('_mirror')] if n.endswith('_mirror') else n

def bucket(n, mod=10):
    return int(hashlib.md5(n.encode()).hexdigest(), 16) % mod

train, val = [], []
for i, n in enumerate(names):
    (val if bucket(base_name(n)) == 0 else train).append(i)  # ~10% val

pairs = sum(1 for n in names if n.endswith('_mirror'))
out = {
    'train_idx': train, 'val_idx': val,
    'train_names': [names[i] for i in train], 'val_names': [names[i] for i in val],
}
json.dump(out, open('/data1/dev/amass_full/split_v1.json', 'w'))
print(f'train {len(train)} val {len(val)} (mirror variants in lib: {pairs})')

# verify no base name appears on both sides
tb = {base_name(n) for n in out['train_names']}
vb = {base_name(n) for n in out['val_names']}
print('base-name overlap across split:', len(tb & vb), '(must be 0)')
