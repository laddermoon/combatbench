"""macro 模式随机先验冒烟视频"""
import sys, time
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/scripts')
import numpy as np
import torch
import imageio
from graph_harness import GraphHarness, LIB

torch.manual_seed(0)
h = GraphHarness(num_envs=1, device='cuda:0', seed=0)
from mjlab_combat import make_g1_combat_env
h.env.close()
h.env = make_g1_combat_env(num_envs=1, device='cuda:0', seed=0, render_mode='rgb_array', auto_reset=False)
h.reset()
h.reset_macro()

prior = torch.as_tensor(np.load(LIB / 'prior_macro_norm.npy'), dtype=torch.float32, device='cuda:0')
dev = 'cuda:0'
frames = []
n_macro = 100  # 100 macro x 5 = 500 控制步 = 10s
jumps = 0
t0 = time.time()
for mi in range(n_macro):
    acts = []
    for rb in (0, 1):
        cur = h.current_anchors(rb)
        row = prior[cur]  # [1, 420]
        # 随机先验策略: 按行采样
        a = torch.multinomial(row + 1e-9, 1).squeeze(-1)
        acts.append(a)
        cont = h.a_cont_of[cur]
        if not ((cont >= 0) & (a == cont.clamp(min=0))).item():
            jumps += 1
    h.macro_step(acts[0], acts[1])
    # 渲染(每 macro 取 2 帧,即每 2-3 控制步一帧)
    if mi % 1 == 0:
        try:
            frame = h.env.render()
        except Exception:
            frame = None
        if frame is not None:
            frames.append(frame)
print('macro done in %.1fs, jumps=%d/%d, frames=%d' % (time.time()-t0, jumps, n_macro*2, len(frames)))
if frames:
    imageio.mimsave('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/outputs/p3b_macro_smoke.mp4', frames, fps=10)
    print('video saved')
