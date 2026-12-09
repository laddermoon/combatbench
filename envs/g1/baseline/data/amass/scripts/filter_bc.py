import json, torch
d = torch.load('/data1/dev/unisupermimic_ws/bc_data/bc_v2.pt', map_location='cpu', weights_only=False)
lib = torch.load('/data1/dev/unisupermimic_ws/data/lib/amass_full_v1.pt', map_location='cpu', weights_only=False)
lib_names = lib['names'] if isinstance(lib, dict) else lib[0]
# verify clip_id indexing aligns with library ordering
assert len(d['clip_names']) == len(lib_names), (len(d['clip_names']), len(lib_names))
same = sum(1 for a, b in zip(d['clip_names'], lib_names) if a == b)
print(f'clip_names alignment: {same}/{len(lib_names)}')
assert same == len(lib_names)

sp = json.load(open('/data1/dev/amass_full/split_v1.json'))
train_set = torch.zeros(len(lib_names), dtype=torch.bool)
train_set[sp['train_idx']] = True
mask = train_set[d['clip_id']]
out = {k: (v[mask] if torch.is_tensor(v) and v.shape[0] == d['clip_id'].shape[0] else v) for k, v in d.items()}
torch.save(out, '/data1/dev/unisupermimic_ws/bc_data/bc_v2_trainonly.pt')
print('kept', int(mask.sum()), '/', len(mask), 'rows ->', '/data1/dev/unisupermimic_ws/bc_data/bc_v2_trainonly.pt')
