"""里程碑评测:加载 rsl-rl checkpoint,argmax 部署,实测伤害/距离/朝向"""
import sys, torch
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/scripts')
from pathlib import Path
ckpt_path = sys.argv[1]
nenv, nsteps = 128, 300

from rslrl_adapter import MacroCombatVecEnv
from tensordict import TensorDict

env = MacroCombatVecEnv(num_envs=nenv, device='cuda:0', seed=1)
actor = env._make_actor().to('cuda:0')
sd = torch.load(ckpt_path, map_location='cuda:0')
actor.load_state_dict(sd.get('actor_state_dict', sd.get('actor', sd)))
actor.eval()
# 对手设为同一代(自博弈快照,近似 u300 后的训练分布)
env.set_opponent(sd.get('actor_state_dict', sd.get('actor', sd)), 99)

env.reset()
dmg_dealt = torch.zeros(nenv, device='cuda:0')
dmg_taken = torch.zeros(nenv, device='cuda:0')
dist_sum, face_sum, cnt = 0.0, 0.0, 0
with torch.no_grad():
    for i in range(nsteps):
        td = TensorDict({'policy': env._obs_cache}, batch_size=[nenv])
        a = actor(td)  # 确定性=argmax
        obs, rew, done, ex = env.step(a)
        dmg_dealt += ex['dmg_dealt']; dmg_taken += ex['dmg_taken']
        dist_sum += env.h.pair_distance().mean().item()
        face_sum += env._facing_error().mean().item(); cnt += 1

print(f'ckpt: {Path(ckpt_path).name}')
print(f'打击伤害(每env均值): {dmg_dealt.mean().item():.4f}  max {dmg_dealt.max().item():.4f}  非零比例 {(dmg_dealt>0).float().mean().item():.2%}')
print(f'被击伤害(每env均值): {dmg_taken.mean().item():.4f}')
print(f'平均距离: {dist_sum/cnt:.2f}m   平均朝向误差: {face_sum/cnt:.2f}rad ({face_sum/cnt*57.3:.0f}°)')
