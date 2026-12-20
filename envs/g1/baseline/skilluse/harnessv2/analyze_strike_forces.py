"""接触力数据分析(analyze_strike_forces.py)——V2.3 攻击质量系数设计的实证基础。

输入:collect_strike_forces.py 产出的 seat*.pt(逐 substep 接触力 + 逐控制步上下文)。
核心分析:
  1. 执行对齐:打击窗口(in-window)内的接触归入各次执行;
  2. 每次执行/目标的力-时间曲线:峰值力、冲量 ∫Fdt、接触时长;
  3. onset 速度:接触新发瞬间打击部位的 geom 线速度;
  4. 位移效应:防守者 pelvis 在接触期 vs 基线的速度/位移变化(效果侧 ground truth);
  5. 冲击型(拳/回旋踢)vs 推送型(push kick)形态对比。

用法:python analyze_strike_forces.py --data-dir runs/strike_force_data [--seats 0,2,9] [--plot]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

GRP_NAMES = ['L_HAND', 'R_HAND', 'L_FOOT', 'R_FOOT']
SEAT_SKILLS = {
    0: 'roundhouse_R', 1: 'double_kick', 2: 'push_kick_R', 3: 'front_kick',
    4: 'sidekick_R', 5: 'back_kick', 6: 'roundhouse_L', 7: 'backfist_R',
    8: 'body_jab_R', 9: 'jab_R', 10: 'cross_L', 11: 'hook_L', 12: 'hook_R',
}


def load_seat(path):
    d = torch.load(path, weights_only=False)
    return d


def resolve_contacts(data):
    """contact 行解析成语义记录。返回 numpy 结构化数组:
    (substep, env, direction, group, target_cls, strike_geom_global, target_geom_global, fx, fy, fz, fmag)"""
    c = data['contacts'].numpy()
    roles = data['geom_roles'].numpy()
    n = c.shape[0]
    g0 = c[:, 2].astype(np.int64)
    g1 = c[:, 3].astype(np.int64)
    r0 = roles[g0].astype(np.int64)
    r1 = roles[g1].astype(np.int64)
    out = np.zeros((n, 11), dtype=np.float64)
    out[:, 0] = c[:, 0]   # substep
    out[:, 1] = c[:, 1]   # env
    # 方向/组/目标: striker bit0-3=a 攻击方(方向0= a击b)配 b 目标 bit10/11;bit4-7 反之
    # 简化:striker 在 geom0 还是 geom1 都可能,统一规范化——striker 的角色位 < 8,目标位 >= 8
    s_is0 = ((r0 & 0xFF) != 0) & ((r1 & 0xF00) != 0)   # geom0=striker, geom1=target
    s_bits = np.where(s_is0, r0 & 0xFF, r1 & 0xFF)
    t_bits = np.where(s_is0, r1 & 0xF00, r0 & 0xF00)
    # striker bit 0-3 → a 击打(方向0);bit4-7 → b 击打(方向1)
    grp_local = np.zeros(n, dtype=np.int64)
    direction = np.zeros(n, dtype=np.int64)
    for bit in range(8):
        m = (s_bits & (1 << bit)) != 0
        direction[m] = 0 if bit < 4 else 1
        grp_local[m] = bit % 4
    # 目标类:bit8/10=核心(1), bit9/11=四肢(0)
    tgt_cls = np.zeros(n, dtype=np.int64)
    tgt_cls[((t_bits & (1 << 8)) != 0) | ((t_bits & (1 << 10)) != 0)] = 1
    out[:, 2] = direction
    out[:, 3] = grp_local
    out[:, 4] = tgt_cls
    out[:, 5] = np.where(s_is0, g0, g1)   # strike geom global id
    out[:, 6] = np.where(s_is0, g1, g0)   # target geom global id
    out[:, 7:10] = c[:, 4:7]
    out[:, 10] = np.linalg.norm(c[:, 4:7], axis=1)
    return out


def execution_windows(data, own_clip, s, e):
    """从 ctrl 上下文重建每次执行的窗口区间(substep 分辨率)。

    in-window 控制步 = motion==own_clip & s<=frame<e(攻击者 = robot_a)。
    返回 list per env: [(ctrl_start, ctrl_end, substep_start, substep_end), ...]
    区间按控制步连续段分组;substep 映射经 substep_align。
    """
    ctrl = data['ctrl']
    mo = ctrl['motion_a'].numpy()          # [C, nenv]
    fr = ctrl['frame_a'].numpy()
    align = ctrl['substep_align'].numpy()  # [C]
    C, nenv = mo.shape
    in_win = (mo == own_clip) & (fr >= s) & (fr < e)
    per_env = []
    for env_i in range(nenv):
        segs = []
        k = 0
        while k < C:
            if in_win[k, env_i]:
                k0 = k
                while k < C and in_win[k, env_i]:
                    k += 1
                k1 = k - 1
                sub0 = int(align[k0 - 1]) + 1 if k0 > 0 else 1
                sub1 = int(align[k1])
                segs.append((k0, k1, sub0, sub1))
            else:
                k += 1
        per_env.append(segs)
    return per_env


def per_execution_force_profile(recs, win_segs):
    """把接触行分配到执行:按 (env, substep ∈ 执行区间)。

    返回 list of dict:env/direction/group 分布/逐 substep 合力曲线(core 与 limb 分计)。
    同一执行内所有打击接触按 substep 聚合(多 geom 同时接触求合力——
    冲量是对目标整体动量转移的度量,必须按目标求和而不是按 geom 分开)。
    """
    dt = 0.005
    # 索引:env → substep 排序行
    out = []
    for env_i, segs in enumerate(win_segs):
        m_env = recs[:, 1] == env_i
        rows = recs[m_env]
        for (k0, k1, sub0, sub1) in segs:
            m = (rows[:, 0] >= sub0) & (rows[:, 0] <= sub1)
            r = rows[m]
            if r.shape[0] == 0:
                out.append({'env': env_i, 'ctrl_span': (k0, k1), 'substep_span': (sub0, sub1),
                            'empty': True})
                continue
            # 逐 substep 按目标类聚合合力模长和(同一 substep 多 geom 并行接触)
            prof = {}
            for cls in (0, 1):
                rc = r[r[:, 4] == cls]
                if rc.shape[0] == 0:
                    prof[cls] = {'t': np.array([]), 'f': np.array([])}
                    continue
                ts = np.unique(rc[:, 0])
                fsum = np.array([rc[rc[:, 0] == t, 10].sum() for t in ts])
                prof[cls] = {'t': ts, 'f': fsum}
            out.append({
                'env': env_i, 'ctrl_span': (k0, k1), 'substep_span': (sub0, sub1),
                'empty': False, 'profile': prof,
                'impulse_core': float((prof[1]['f'] * dt).sum()) if len(prof[1]['f']) else 0.0,
                'impulse_limb': float((prof[0]['f'] * dt).sum()) if len(prof[0]['f']) else 0.0,
                'peak_core': float(prof[1]['f'].max()) if len(prof[1]['f']) else 0.0,
                'peak_limb': float(prof[0]['f'].max()) if len(prof[0]['f']) else 0.0,
                'contact_dur_core': float(len(prof[1]['f']) * dt),
                'contact_dur_limb': float(len(prof[0]['f']) * dt),
                'groups': sorted(set(r[:, 3].astype(int).tolist())),
                'n_contact_rows': int(r.shape[0]),
            })
    return out


def onset_velocity(data, recs, ent_geom_names):
    """每次执行内:新发接触(onset)时刻打击 geom 的线速度模长。

    全局 geom id → 去前缀名 → entity 局部索引(geom_vel_[a/b] 的 dim2)。
    onset 定义:同一 (env, strike_geom) 在执行区间内第一次出现接触的 substep;
    速度取该 substep 所属控制步的 geom_vel(50Hz 采样,打击肢体在接触前速度平滑,足够)。
    攻击者 = robot_a(方向0);方向1 的接触在采集中是防守者肢体碰到攻击者,不计入。
    """
    ctrl = data['ctrl']
    align = ctrl['substep_align'].numpy()
    geom_vel = ctrl['geom_vel_a'].numpy()  # [C, nenv, 68, 3]
    names = data['geom_names']
    idx_of = {}
    for i, n in enumerate(names):
        if n.startswith('robot_a/'):
            key = n.split('/', 1)[1]
            if key in ent_geom_names:
                idx_of[i] = ent_geom_names.index(key)
    out = {}
    # 逐 env 逐执行——调用方按行过滤后传入简化:这里对全部方向0行计算 onset
    rows = recs[recs[:, 2] == 0]
    keys = {}
    for r in rows:
        key = (int(r[1]), int(r[5]))  # (env, strike geom)
        t = int(r[0])
        if key not in keys or t < keys[key][0]:
            keys[key] = (t, int(r[5]))
    res = []
    for (env_i, sg), (t, _sg) in keys.items():
        if sg not in idx_of:
            continue
        # t → 控制步:第一个 align >= t 的下标
        k = int(np.searchsorted(align, t))
        if k >= geom_vel.shape[0]:
            k = geom_vel.shape[0] - 1
        local = idx_of[sg]
        v = geom_vel[k, env_i, local]
        res.append({'env': env_i, 'strike_geom': sg, 'substep': t, 'speed': float(np.linalg.norm(v))})
    return res


def pelvis_displacement_profile(data, win_segs):
    """每次执行:接触期防守者 pelvis 水平速度模长变化(效应侧 ground truth)。

    简化口径:执行窗口内 mean|pelvis_vel_xy| vs 窗口前 0.5s 基线 mean 的差。
    正值 = 防守者被推/震得更动。返回 per-exec 数组对齐 win_segs 顺序。
    """
    ctrl = data['ctrl']
    pv = ctrl['pelvis_vel_b'].numpy()  # [C, nenv, 3]
    out = []
    for env_i, segs in enumerate(win_segs):
        for (k0, k1, _s0, _s1) in segs:
            base0 = max(0, k0 - 25)
            base = np.linalg.norm(pv[base0:k0, env_i, :2], axis=1).mean() if k0 > base0 else 0.0
            during = np.linalg.norm(pv[k0:k1 + 1, env_i, :2], axis=1).mean()
            out.append(float(during - base))
    return out


def export_example_curves(exs_by_seat, outdir):
    """每席位导出峰值最高的 3 次执行的核心力-时间曲线(PNG)——冲击 vs 推送形态目视证据。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for seat, exs in exs_by_seat.items():
        hit = [x for x in exs if not x.get('empty') and x.get('peak_core', 0) > 0]
        if not hit:
            continue
        hit.sort(key=lambda x: -x['peak_core'])
        fig, axes = plt.subplots(1, min(3, len(hit)), figsize=(15, 3.5), sharey=True)
        if not isinstance(axes, np.ndarray):
            axes = [axes]
        for ax, x in zip(axes, hit[:3]):
            for cls, color, lbl in ((1, 'red', 'core'), (0, 'steelblue', 'limb')):
                p = x['profile'][cls]
                if len(p['t']):
                    t = (p['t'] - p['t'][0]) * 0.005
                    ax.plot(t, p['f'], color=color, lw=1.2, label=lbl)
            ax.set_title(f"exec@{x['ctrl_span'][0]} peak{x['peak_core']:.0f}N J{x['impulse_core']:.1f}N·s", fontsize=9)
            ax.set_xlabel('s')
            ax.legend(fontsize=7)
        axes[0].set_ylabel('F (N)')
        fig.suptitle(f'seat{seat} force-time curves (top-3 peak execs)')
        fig.tight_layout()
        fig.savefig(outdir / f'seat{seat:02d}_curves.png', dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='runs/strike_force_data')
    ap.add_argument('--seats', default=None)
    args = ap.parse_args()

    dd = Path(args.data_dir)
    # atom 窗口:clip 名 → (s,e)。经 atom_annotations + 库 clip 序对齐
    from specialist_common import attack_clip_ids
    clips_meta = json.load(open('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite/clips_meta.json'))
    ann = json.load(open('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_annotations.json'))
    clip_ids = attack_clip_ids()
    seat_clip = {}
    for seat in range(13):
        ci = clip_ids[seat]
        name = clips_meta[ci]['name']
        key = name if name in ann['clips'] else None
        if key is None:
            # 尝试前缀匹配
            cands = [k for k in ann['clips'] if k in name or name in k]
            key = cands[0] if cands else None
        a = ann['clips'][key] if key else None
        seat_clip[seat] = (ci, name, a['atom_start'], a['atom_end'])

    ent_geom_names = json.load(open(dd / 'entity_geom_names.json'))
    seats = [int(x) for x in args.seats.split(',')] if args.seats else sorted(SEAT_SKILLS)
    summary_rows = []
    exs_by_seat = {}
    corr_rows = []
    for seat in seats:
        path = dd / f'seat{seat:02d}.pt'
        if not path.exists():
            print(f'seat{seat}: 数据不存在,跳过')
            continue
        data = load_seat(path)
        recs = resolve_contacts(data)
        ci, cname, s, e = seat_clip[seat]
        wins = execution_windows(data, ci, s, e)
        n_win = sum(len(x) for x in wins)
        exs = per_execution_force_profile(recs, wins)
        hit_exs = [x for x in exs if not x.get('empty')]
        ic = np.array([x['impulse_core'] for x in hit_exs]) if hit_exs else np.array([0.0])
        il = np.array([x['impulse_limb'] for x in hit_exs]) if hit_exs else np.array([0.0])
        pc = np.array([x['peak_core'] for x in hit_exs]) if hit_exs else np.array([0.0])
        dc = np.array([x['contact_dur_core'] for x in hit_exs]) if hit_exs else np.array([0.0])
        # onset 速度 + 位移效应(效应对齐:pelvis 数组与 exs 同序)
        onsets = onset_velocity(data, recs, ent_geom_names)
        osp = np.array([o['speed'] for o in onsets]) if onsets else np.array([0.0])
        disp = pelvis_displacement_profile(data, wins)
        exs_by_seat[seat] = exs
        # 冲量-位移相关性(效应侧验证):per-exec impulse_core+limb vs pelvis 速度增量
        if len(hit_exs) >= 10 and len(disp) == len(exs):
            tot_j = np.array([x['impulse_core'] + x['impulse_limb'] if not x.get('empty') else 0.0 for x in exs])
            dd_arr = np.array(disp)
            m = tot_j > 1.0
            if m.sum() >= 10 and dd_arr[m].std() > 1e-9 and tot_j[m].std() > 1e-9:
                r = float(np.corrcoef(tot_j[m], dd_arr[m])[0, 1])
                corr_rows.append((seat, r, int(m.sum())))
        # 有 core 接触的执行子集
        core_hit = ic > 0
        summary_rows.append({
            'seat': seat, 'skill': SEAT_SKILLS[seat], 'exec_windows': n_win,
            'with_contact': len(hit_exs),
            'core_frac': float(core_hit.mean()) if len(hit_exs) else 0.0,
            'impulse_core_med': float(np.median(ic[core_hit])) if core_hit.any() else 0.0,
            'impulse_core_p90': float(np.percentile(ic[core_hit], 90)) if core_hit.any() else 0.0,
            'impulse_limb_med': float(np.median(il[il > 0])) if (il > 0).any() else 0.0,
            'peak_core_med': float(np.median(pc[core_hit])) if core_hit.any() else 0.0,
            'peak_core_p90': float(np.percentile(pc[core_hit], 90)) if core_hit.any() else 0.0,
            'dur_core_med': float(np.median(dc[core_hit])) if core_hit.any() else 0.0,
            'onset_v_med': float(np.median(osp)) if len(osp) else 0.0,
            'onset_v_p90': float(np.percentile(osp, 90)) if len(osp) else 0.0,
        })

    print(f'\n{"seat":>4} {"skill":<13} {"exec":>5} {"w/contact":>9} {"core%":>6} '
          f'{"Jcore_med":>9} {"Jcore_p90":>9} {"Jlmb_med":>8} {"Fcore_med":>9} {"Fcore_p90":>9} {"durCore":>8} {"onsetV":>7}')
    for r in summary_rows:
        print(f"{r['seat']:>4} {r['skill']:<13} {r['exec_windows']:>5} {r['with_contact']:>9} "
              f"{r['core_frac']:>6.2f} {r['impulse_core_med']:>9.1f} {r['impulse_core_p90']:>9.1f} "
              f"{r['impulse_limb_med']:>8.1f} {r['peak_core_med']:>9.1f} {r['peak_core_p90']:>9.1f} {r['dur_core_med']:>8.3f} "
              f"{r['onset_v_med']:>6.2f}")
    print('\n单位:冲量 N·s,峰值力 N,接触时长 s,onsetV m/s(新发接触时打击部位速度)。')
    if corr_rows:
        print('\n冲量-位移相关性(per-exec 总冲量 vs 防守者 pelvis 水平速度增量,效应侧验证):')
        for seat, r, n in corr_rows:
            print(f'  seat{seat} ({SEAT_SKILLS[seat]}): r={r:.2f} (n={n})')
    export_example_curves(exs_by_seat, dd / 'curves')
    print(f'\n曲线图 -> {dd}/curves/')


if __name__ == '__main__':
    main()
