"""原子段表(纯逻辑,无 MuJoCo 依赖)——V2 锁定语义的数学核心。

数据源: data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json
  atom_window_rel_v2lock = [s, e](输出 clip 相对帧,闭区间,已含 ceil5 取整
  与末锚点钳位,与 TRAINING_PLAN_V2 §1.1 一致)

锚点分类(规格 §1.1):
  entry     f <= s   可作为跳转目标;跳入即锁
  interior  s < f <= e   永不可作为跳转目标(只能锁定中续播经过)
  post      f > e    可自由跳入

自证完备性(实施评审已验证,此处作为注释存证):
  entry 位置满足 f <= s < e ⇒ entry 锚点处必为锁定态
  ⇒ 自由态时 cont(cur) 永不落在 interior ⇒ free 掩码不需要 cont 例外
  locked ⇒ f < e <= f_last ⇒ cont(cur) != -1 恒成立

本模块只做数学,不碰物理/harness;全部函数纯 torch,便于无 GPU 单测。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

DEFAULT_MANIFEST = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json'


class AtomTable:
    """per-clip / per-anchor 原子段属性(torch tensors,可在任意 device)。"""

    def __init__(self, n_clips: int, n_anchors: int, device):
        self.n_clips = n_clips
        self.n_anchors = n_anchors
        dev = device
        # per-clip(按 motion/clip id 索引)
        self.c_has_atom = torch.zeros(n_clips, dtype=torch.bool, device=dev)
        self.c_atom_s = torch.zeros(n_clips, dtype=torch.long, device=dev)
        self.c_atom_e = torch.zeros(n_clips, dtype=torch.long, device=dev)
        # per-anchor(按 anchor idx 索引)
        self.a_is_entry = torch.zeros(n_anchors, dtype=torch.bool, device=dev)
        self.a_is_interior = torch.zeros(n_anchors, dtype=torch.bool, device=dev)
        self.a_is_post = torch.zeros(n_anchors, dtype=torch.bool, device=dev)
        # 元信息(文本,校验/日志用)
        self.clip_names: list[str] = []
        self.adjustments: dict[str, int] = {}  # clip -> atom_end_adjustment(钳位丢帧记录)

    # ---- 核心判定(全部 vectorized) ----
    def locked(self, motion_id: torch.Tensor, frame_id: torch.Tensor) -> torch.Tensor:
        """locked(m,f) ⇔ clip m 有原子段 ∧ f < e_m(规格 §1.2,无状态)。"""
        return self.c_has_atom[motion_id] & (frame_id < self.c_atom_e[motion_id])

    def in_atom_frames(self, motion_id: torch.Tensor, frame_id: torch.Tensor) -> torch.Tensor:
        """逐控制步:当前播放帧 ∈ [s, e] 闭区间 且 clip 有原子段(奖励门控用)。"""
        return (self.c_has_atom[motion_id]
                & (frame_id >= self.c_atom_s[motion_id])
                & (frame_id <= self.c_atom_e[motion_id]))


def load_atom_table(clips_meta: list[dict], anchors: list[dict], device,
                    manifest_path: str | Path = DEFAULT_MANIFEST,
                    attack_clips: set[int] | None = None) -> AtomTable:
    """装载 + fail-loud 校验。

    clips_meta: frame_library clips_meta.json(按 clip id 排序的 list)
    anchors:    anchor_info.json 的 anchors 列表(含 clip/t 字段)
    attack_clips: V2.1 原子性仅限攻击 clip(SPEC_V2_1 §2)——传入攻击 clip id 集合后,
        其余 clip 即使有原子段数据也按无原子段处理(防守/起身永不锁定)。
    """
    man = json.loads(Path(manifest_path).read_text())['clips']
    n_clips = len(clips_meta)
    n_anchors = len(anchors)
    tab = AtomTable(n_clips, n_anchors, device)

    lib_names = [m['name'] for m in clips_meta]
    if set(lib_names) != set(man.keys()):
        raise ValueError(f'库 clip 与原子段 manifest 不一致: lib-only={sorted(set(lib_names) - set(man))}, '
                         f'manifest-only={sorted(set(man) - set(lib_names))}')
    tab.clip_names = lib_names

    # ---- per-clip 装载与校验 ----
    for cid, m in enumerate(clips_meta):
        info = man[m['name']]
        if not info['has_atom']:
            continue
        if attack_clips is not None and cid not in attack_clips:
            continue  # V2.1: 非攻击 clip 不参与原子锁定
        s, e = info['atom_window_rel_v2lock']
        n_anchor = int(m['n_anchor'])
        if int(info['n_anchor']) != n_anchor:
            raise ValueError(f"{m['name']}: manifest n_anchor={info['n_anchor']} != 库 n_anchor={n_anchor}")
        f_last = 5 * (n_anchor - 1)
        if not (0 <= s < e):
            raise ValueError(f"{m['name']}: 原子段非法 [s={s},e={e}](要求 0<=s<e 严格,否则 atom_phase 除零)")
        if e > f_last:
            raise ValueError(f"{m['name']}: e={e} 超出末锚点 {f_last}(v2lock 表不应出现,数据生成错误)")
        adj = int(info.get('atom_end_adjustment', 0))
        if adj != 0:
            tab.adjustments[m['name']] = adj
        tab.c_has_atom[cid] = True
        tab.c_atom_s[cid] = s
        tab.c_atom_e[cid] = e

    # ---- per-anchor 分类,并与 manifest 的 anchor_roles_v2 交叉校验 ----
    a_motion = torch.as_tensor([a['clip'] for a in anchors], dtype=torch.long)
    a_frame = torch.as_tensor([a['t'] for a in anchors], dtype=torch.long)
    for aidx in range(n_anchors):
        cid = int(a_motion[aidx])
        f = int(a_frame[aidx])
        if not bool(tab.c_has_atom[cid]):
            continue  # 无原子段 clip:全部 free,三类均 False
        s = int(tab.c_atom_s[cid])
        e = int(tab.c_atom_e[cid])
        if f <= s:
            tab.a_is_entry[aidx] = True
        elif f <= e:
            tab.a_is_interior[aidx] = True
        else:
            tab.a_is_post[aidx] = True

    # 交叉校验:entry/interior/post 的锚点序数范围与 manifest 文档值一致
    for cid, m in enumerate(clips_meta):
        info = man[m['name']]
        if not info['has_atom']:
            continue
        if attack_clips is not None and cid not in attack_clips:
            continue
        k0 = int(m['n_anchor'])
        roles = info['anchor_roles_v2']
        aids = [i for i in range(n_anchors) if int(a_motion[i]) == cid]
        if len(aids) != k0:
            raise ValueError(f"{m['name']}: 锚点数 {len(aids)} != n_anchor {k0}")
        def set_of(mask):
            return {i - aids[0] for i in aids if bool(mask[i])}
        def set_of_range(lohi):
            lo, hi = int(lohi[0]), int(lohi[1])
            return set(range(lo, hi + 1)) if lo <= hi else set()  # lo>hi = 空集哨兵
        for role, mask in (('entry', tab.a_is_entry), ('interior', tab.a_is_interior), ('post', tab.a_is_post)):
            got = set_of(mask)
            want = set_of_range(roles[role])
            if got != want:
                raise ValueError(f"{m['name']}: anchor role {role} 计算集合 {sorted(got)} != manifest {sorted(want)}")

    # 数学不变量自检(理论上恒成立,数据错误时暴露)
    for cid in range(n_clips):
        if not bool(tab.c_has_atom[cid]):
            continue
        e = int(tab.c_atom_e[cid])
        n_anchor = int(clips_meta[cid]['n_anchor'])
        assert e <= 5 * (n_anchor - 1), 'e <= f_last 必须成立'

    n_atom = int(tab.c_has_atom.sum().item())
    print(f'[atom_table] {n_atom}/{n_clips} clips 带原子段; '
          f'entry/interior/post 锚点: {int(tab.a_is_entry.sum())}/{int(tab.a_is_interior.sum())}/{int(tab.a_is_post.sum())}; '
          f'钳位调整: {tab.adjustments or "无"}', flush=True)
    return tab
