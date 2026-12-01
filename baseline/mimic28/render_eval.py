"""mimic28 视频评估两阶段工具。

阶段1（本进程，含torch）: python3 render_eval.py act <model.pt> <acts.npy> [start_frame]
阶段2（无torch子进程）: python3 render_eval.py render <acts.npy> <out.mp4> [start_frame]
一键: python3 render_eval.py go <model.pt> <out.mp4> [start_frame]
"""
import sys, os
os.environ['DM_RAW_OBS'] = '1'
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, '..', '..')))

DEFAULT_MOTION = 'mocap/humanoid28/data/core/accad_m2ma_kicks_g13_cresent_right.npz'
MOTION = os.environ.get('DM_MOTION', DEFAULT_MOTION)


def stage_act(model_path, acts_path, start_f):
    import numpy as np
    import torch
    from h28_vec_env import H28VecEnv
    import learning.ppo_model as ppo_model

    env = H28VecEnv(num_envs=1, device='cpu', motion=MOTION, seed=0)
    sim = env._sims[0]
    sd = torch.load(model_path, map_location='cpu')
    model = ppo_model.PPOModel({'actor_net': 'fc_2layers_1024units', 'actor_init_output_scale': 0.01,
                                'actor_std_type': 'FIXED', 'action_std': 0.05,
                                'critic_net': 'fc_2layers_1024units'}, env)
    model.load_state_dict({k[len('_model.'):]: v for k, v in sd.items() if k.startswith('_model.')})
    model.eval()
    obs_mean = sd.get('_obs_norm._mean')
    obs_std = sd.get('_obs_norm._std')

    sim.reset(seed=0, options={'start_time': start_f / 30.0})
    import numpy as _np
    clip_len = len(_np.load(MOTION)['joint_pos'])
    acts = []
    for k in range(clip_len - start_f + 1):
        obs = torch.tensor(sim.compute_obs_a(), dtype=torch.float32)[None]
        with torch.no_grad():
            nobs = obs
            if obs_mean is not None:
                nobs = torch.clamp((obs - obs_mean) / torch.clamp_min(obs_std, 1e-5), -10.0, 10.0)
            a = model.eval_actor(nobs).mode
        a = a[0].numpy().astype(np.float32)
        acts.append(a)
        sim.set_action({'robot_a': a, 'robot_b': None})
        for _ in range(20):
            sim.physical_step()
    np.save(acts_path, np.array(acts))
    print('acts saved: %s (%d frames)' % (acts_path, len(acts)))


def stage_render(acts_path, out_mp4, start_f):
    import numpy as np
    import imageio
    import mujoco  # noqa — 本进程无 torch，osmesa 安全
    from baseline.deepmimic28.sim import DeepMimic28Simulator
    acts = np.load(acts_path)
    sim = DeepMimic28Simulator(motion=MOTION,
                               control_freq=30.0, episode_steps=300, normalize_actions=True)
    sim.reset(seed=0, options={'start_time': start_f / 30.0})
    frames = []
    for a in acts:
        sim.set_action({'robot_a': a, 'robot_b': None})
        for _ in range(20):
            sim.physical_step()
        img = sim.get_broadcastview_image()
        if img is not None:
            frames.append(img)
    imageio.mimsave(out_mp4, frames, fps=30)
    print('video saved: %s (%d frames)' % (out_mp4, len(frames)))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'act':
        stage_act(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif cmd == 'render':
        stage_render(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif cmd == 'go':
        import subprocess, tempfile
        model_path, out_mp4 = sys.argv[2], sys.argv[3]
        start_f = sys.argv[4] if len(sys.argv) > 4 else '2'
        tmp = tempfile.mktemp(suffix='.npy')
        env = dict(os.environ)
        env['PYTHONPATH'] = 'baseline/mimic28:.'
        env['MUJOCO_GL'] = 'osmesa'
        r1 = subprocess.run([sys.executable, __file__, 'act', model_path, tmp, start_f],
                            cwd=os.path.abspath(os.path.join(_HERE, '..', '..')), env=env,
                            capture_output=True, text=True)
        print(r1.stdout[-300:] if r1.stdout else '', r1.stderr[-500:] if r1.returncode else '')
        if r1.returncode == 0:
            r2 = subprocess.run([sys.executable, __file__, 'render', tmp, out_mp4, start_f],
                                cwd=os.path.abspath(os.path.join(_HERE, '..', '..')), env=env,
                                capture_output=True, text=True)
            print(r2.stdout[-300:] if r2.stdout else '', r2.stderr[-500:] if r2.returncode else '')
