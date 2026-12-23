#!/usr/bin/env python3
"""ELITE 原子段抽取与检查视频生成(Harness V2 数据验收用)。

输入:
  - pipeline/out_elite/MANIFEST.json       标注窗/原子段(对齐视频绝对帧号)
  - pipeline/out_elite/videos_raw/*.mp4    pre-padding 视频,帧号与输出 clip 0..L-1 对齐
  - frame_library_elite/padded_clips/*.npz Harness V1 实际消费的 padded 动作数据

输出(默认 ../atom_segments_elite/):
  - npz_annotation/    精确人工标注原子段 [s_rel, e_rel] 闭区间
  - videos_annotation/ 对应检查视频
  - npz_v2lock/        V2 硬锁实际生效段 [s_rel, e_v2] 闭区间
  - videos_v2lock/     对应检查视频
  - ATOM_SEGMENTS_MANIFEST.json

同时生成 ../ATOM_SEGMENTS_V2.md 数据台账。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z

HERE = Path(__file__).resolve().parent
ATOM_SKILL = HERE.parent
DATA_DIR = ATOM_SKILL.parent
PIPE_OUT = HERE / 'out_elite'
RUNTIME_LIB = DATA_DIR / 'frame_library_elite'
DEFAULT_OUT = ATOM_SKILL / 'atom_segments_elite'
DEFAULT_DOC = ATOM_SKILL / 'ATOM_SEGMENTS_V2.md'
FPS = 50
TS_KEYS = ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')

ATTACK_SUBTYPES = {
    'jab', 'cross', 'hook', 'uppercut', 'backfist',
    'front_kick', 'roundhouse', 'push_kick', 'sidekick', 'back_kick',
    'crescent_kick', 'spinning_back_kick', 'double_kick', 'capoeira',
}
DEFENSE_SUBTYPES = {'block', 'dodge', 'duck'}
LEG_SUBTYPES = {'front_kick', 'roundhouse', 'push_kick', 'sidekick', 'back_kick', 'double_kick'}


def probe_frames(path: Path) -> int:
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(path),
    ], text=True).strip()
    if not out.isdigit():
        raise RuntimeError(f'ffprobe 无法读取帧数: {path}: {out!r}')
    return int(out)


def cut_video(src: Path, start: int, end: int, dst: Path) -> None:
    """帧精确截取 [start,end] 闭区间;重编码保证帧级精确与播放器兼容。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"select='between(n,{start},{end})',setpts=N/{FPS}/TB"
    subprocess.run([
        'ffmpeg', '-y', '-v', 'error', '-i', str(src),
        '-vf', vf, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
        '-movflags', '+faststart', str(dst),
    ], check=True)
    expect = end - start + 1
    got = probe_frames(dst)
    if got != expect:
        raise RuntimeError(f'{dst} 帧数错误: got {got}, expect {expect} ({start}-{end})')


def write_atom_npz(src: Path, start: int, end: int, dst: Path, extract_info: dict) -> None:
    """从 padded npz 抽取 [start,end] 闭区间;时间序列键切片,静态键原样复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    d = _load_npz_validated(src, allow_pickle=True)
    missing = [k for k in TS_KEYS if k not in d]
    if missing:
        raise KeyError(f'{src} 缺少时间序列键: {missing}')
    total = int(d['joint_pos'].shape[0])
    if not (0 <= start <= end < total):
        raise ValueError(f'{src.name}: 抽取区间 [{start},{end}] 越界,total={total}')
    out = {}
    for key in d.keys():
        arr = d[key]
        if key in TS_KEYS:
            if int(arr.shape[0]) != total:
                raise ValueError(f'{src.name}:{key} 首维 {arr.shape[0]} != joint_pos {total}')
            out[key] = arr[start:end + 1].copy()
        else:
            out[key] = arr

    if 'clip_meta_json' in d:
        meta = json.loads(str(d['clip_meta_json'].item()))
        meta['atom_segment_extraction'] = extract_info
        out['clip_meta_json'] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez(dst, **out)

    check = _load_npz_validated(dst, allow_pickle=True)
    got = int(check['joint_pos'].shape[0])
    expect = end - start + 1
    if got != expect:
        raise RuntimeError(f'{dst} npz 帧数错误: got {got}, expect {expect}')


def role_ranges(s_rel: int, e_v2: int, n_anchor: int) -> dict:
    """按 V2 规则计算 entry/interior/post 锚点编号区间。"""
    entry_last = s_rel // 5
    interior_first = entry_last + 1
    interior_last = e_v2 // 5
    post_first = interior_last + 1
    post_last = n_anchor - 1
    return {
        'entry': [0, entry_last],
        'interior': [interior_first, interior_last],
        'post': [post_first, post_last],
    }


def fmt_range(rng: list[int]) -> str:
    lo, hi = rng
    if lo > hi:
        return '—'
    if lo == hi:
        return f'A{lo}'
    return f'A{lo}..A{hi}'


def group_of(subtype: str, has_atom: bool) -> str:
    if not has_atom:
        return '移动/姿态(无原子段)'
    if subtype == 'getup':
        return '起身'
    if subtype in DEFENSE_SUBTYPES:
        return '防守'
    if subtype in LEG_SUBTYPES:
        return '攻击-腿法'
    if subtype in ATTACK_SUBTYPES:
        return '攻击-拳法'
    raise ValueError(f'未知 subtype: {subtype}')


def load_entries() -> list[dict]:
    pipe_manifest = json.load(open(PIPE_OUT / 'MANIFEST.json'))
    clips_meta = json.load(open(RUNTIME_LIB / 'clips_meta.json'))
    subtype_of = {m['name']: m['subtype'] for m in clips_meta}
    entries = []
    for name in sorted(pipe_manifest):
        x = pipe_manifest[name]
        if name not in subtype_of:
            raise KeyError(f'{name} 不在 {RUNTIME_LIB / "clips_meta.json"}')
        ss, se = x['annotation_window']
        skill_start = 0 if ss is None else int(ss)
        ast, aen = x['atom_window']
        has_atom = ast is not None
        subtype = subtype_of[name]
        ent = {
            'name': name,
            'subtype': subtype,
            'group': group_of(subtype, has_atom),
            'annotation_window_abs': [ss, se],
            'atom_window_abs': [ast, aen],
            'L_annotated': int(x['L_annotated']),
            'n_anchor': int(x['n_anchor']),
            'T_total': int(x['T_total']),
            'source_npz': x['source_npz'],
            'velocity_scale': x['velocity_scale'],
        }
        if has_atom:
            s_rel = int(ast) - skill_start
            e_rel = int(aen) - skill_start
            f_last = 5 * (int(x['n_anchor']) - 1)
            e_v2 = min(int(math.ceil(e_rel / 5.0) * 5), f_last)
            if not (0 <= s_rel <= e_rel < int(x['L_annotated'])):
                raise ValueError(f'{name}: atom rel [{s_rel},{e_rel}] 越界 L={x["L_annotated"]}')
            if not (0 <= e_v2 < int(x['L_annotated'])):
                raise ValueError(f'{name}: e_v2={e_v2} 越界 L={x["L_annotated"]}')
            roles = role_ranges(s_rel, e_v2, int(x['n_anchor']))
            ent.update({
                'atom_window_rel_annotation': [s_rel, e_rel],
                'atom_len_annotation': e_rel - s_rel + 1,
                'atom_end_v2': e_v2,
                'atom_window_rel_v2lock': [s_rel, e_v2],
                'atom_len_v2lock': e_v2 - s_rel + 1,
                'atom_end_adjustment': e_v2 - e_rel,
                'anchor_roles_v2': roles,
            })
        entries.append(ent)
    return entries


def build_outputs(entries: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema': 'atom_segments_elite_v1',
        'fps': FPS,
        'inputs': {
            'pipeline_manifest': str(PIPE_OUT / 'MANIFEST.json'),
            'pipeline_videos_raw': str(PIPE_OUT / 'videos_raw'),
            'runtime_npz': str(RUNTIME_LIB / 'padded_clips'),
        },
        'clips': {},
    }
    for ent in entries:
        name = ent['name']
        raw_video = PIPE_OUT / 'videos_raw' / f'{name}.mp4'
        runtime_npz = RUNTIME_LIB / 'padded_clips' / f'{name}.npz'
        if not raw_video.exists():
            raise FileNotFoundError(raw_video)
        if not runtime_npz.exists():
            raise FileNotFoundError(runtime_npz)
        pipe_npz = PIPE_OUT / 'npz' / f'{name}.npz'
        if not pipe_npz.exists():
            raise FileNotFoundError(pipe_npz)
        dp = _load_npz_validated(pipe_npz, allow_pickle=True)
        dr = _load_npz_validated(runtime_npz, allow_pickle=True)
        for key in TS_KEYS:
            if not np.array_equal(dp[key], dr[key]):
                raise RuntimeError(f'{name}:{key} pipeline npz 与 runtime library npz 不一致')
        raw_frames = probe_frames(raw_video)
        if raw_frames != ent['L_annotated']:
            raise RuntimeError(f'{name}: videos_raw 帧数 {raw_frames} != L {ent["L_annotated"]}')
        item = {
            'has_atom': ent['atom_window_abs'][0] is not None,
            'subtype': ent['subtype'],
            'group': ent['group'],
            'annotation_window_abs': ent['annotation_window_abs'],
            'atom_window_abs': ent['atom_window_abs'],
            'L_annotated': ent['L_annotated'],
            'n_anchor': ent['n_anchor'],
            'T_total': ent['T_total'],
        }
        if item['has_atom']:
            s, e = ent['atom_window_rel_annotation']
            ev = ent['atom_end_v2']
            ann_info = {
                'coordinate': 'output_clip_relative',
                'semantics': 'human_annotation_exact',
                'start': s, 'end': e, 'inclusive': True,
                'source_clip': name,
            }
            v2_info = {
                'coordinate': 'output_clip_relative',
                'semantics': 'harness_v2_effective_lock',
                'start': s, 'end': ev, 'inclusive': True,
                'source_clip': name,
                'end_rule': 'min(ceil5(e_annotation), last_anchor_frame)',
            }
            ann_npz = out_dir / 'npz_annotation' / f'{name}.npz'
            ann_vid = out_dir / 'videos_annotation' / f'{name}.mp4'
            v2_npz = out_dir / 'npz_v2lock' / f'{name}.npz'
            v2_vid = out_dir / 'videos_v2lock' / f'{name}.mp4'
            write_atom_npz(runtime_npz, s, e, ann_npz, ann_info)
            write_atom_npz(runtime_npz, s, ev, v2_npz, v2_info)
            cut_video(raw_video, s, e, ann_vid)
            cut_video(raw_video, s, ev, v2_vid)
            item.update({
                'atom_window_rel_annotation': [s, e],
                'atom_window_rel_v2lock': [s, ev],
                'atom_end_adjustment': ent['atom_end_adjustment'],
                'anchor_roles_v2': ent['anchor_roles_v2'],
                'npz_annotation': str(ann_npz),
                'video_annotation': str(ann_vid),
                'npz_v2lock': str(v2_npz),
                'video_v2lock': str(v2_vid),
            })
        manifest['clips'][name] = item
    json.dump(manifest, open(out_dir / 'ATOM_SEGMENTS_MANIFEST.json', 'w'), indent=1, ensure_ascii=False)


def rel_link(doc_path: Path, target: Path) -> str:
    return os.path.relpath(target, doc_path.parent).replace(os.sep, '/')


def write_doc(entries: list[dict], out_dir: Path, doc_path: Path) -> None:
    group_order = ['攻击-腿法', '攻击-拳法', '防守', '起身', '移动/姿态(无原子段)']
    ordered = sorted(entries, key=lambda x: (group_order.index(x['group']), x['name']))
    atom_entries = [x for x in ordered if x['atom_window_abs'][0] is not None]
    free_entries = [x for x in ordered if x['atom_window_abs'][0] is None]

    lines = []
    lines.append('# ATOM_SEGMENTS_V2 —— ELITE 原子段数据与检查视频台账')
    lines.append('')
    lines.append('> 由 `pipeline/build_atom_segments_elite.py` 生成;重跑脚本会重建本文件与全部抽取产物。')
    lines.append('> 本文档中的“相对帧号”均指 **ELITE 输出 clip 帧号**,即 `skill_start` 为 0,50fps,闭区间。')
    lines.append('')
    lines.append('## 1. 数据位置')
    lines.append('')
    lines.append('| 数据 | 位置 | 说明 |')
    lines.append('|---|---|---|')
    rows = [
        ('Harness 实际消费动作库', str(RUNTIME_LIB), 'V1 训练直接消费的 ELITE 库;本文 npz 从这里的 `padded_clips/*.npz` 抽取'),
        ('锚点表', str(RUNTIME_LIB / 'anchor_info.json'), '467 个锚点,stride=5,含 continuation'),
        ('clip 元信息', str(RUNTIME_LIB / 'clips_meta.json'), '注意其中 `atom_window` 仍是标注绝对帧号,不能直接当输出相对帧号'),
        ('pipeline padded npz', str(PIPE_OUT / 'npz'), 'pipeline 直接产物;runtime 库在此基础上补 `quaternion_order`'),
        ('pipeline manifest', str(PIPE_OUT / 'MANIFEST.json'), '逐 clip 的标注窗/原子段绝对帧号、L/n_anchor/T/填充信息'),
        ('pre-padding 检查视频', str(PIPE_OUT / 'videos_raw'), '帧号与输出 clip 的 `0..L-1` 对齐,是本文抽取视频的来源'),
        ('post-padding 完整视频', str(PIPE_OUT / 'videos_padded'), '用于对照原子段结束后的后续帧/填充段'),
        ('人工标注', str(ATOM_SKILL / 'atom_annotations.json'), '`skill_start/skill_end/atom_start/atom_end` 均是对齐视频绝对帧号'),
        ('原始 AMASS npz', '/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/amass_core_v1', '344 个源 npz,50fps'),
        ('原子段抽取产物', str(out_dir), '本文生成的独立原子段 npz 与检查视频'),
    ]
    lines.extend(f'| {a} | `{b}` | {c} |' for a, b, c in rows)
    lines.append('')
    lines.append('## 2. 坐标口径')
    lines.append('')
    lines.append('```text')
    lines.append('标注绝对帧号: atom_start / atom_end       (对齐参考视频时间轴)')
    lines.append('输出相对帧号: s_rel = atom_start - skill_start')
    lines.append('             e_rel = atom_end   - skill_start')
    lines.append('精确标注段:   [s_rel, e_rel] 闭区间')
    lines.append('')
    lines.append('V2 硬锁生效段: [s_rel, e_v2] 闭区间')
    lines.append('             e_v2 = min(ceil5(e_rel), 5·(n_anchor−1))')
    lines.append('```')
    lines.append('')
    lines.append('当前 ELITE 中 20/21 条原子段的 `e_rel` 已经是 5 的倍数,因此精确标注段与 V2 硬锁段相同;')
    lines.append('唯一例外是 `getup_supine_cmu_140_08`: `e_rel=99`,按规则先 ceil 到 100 再钳到最后锚点 95,')
    lines.append('所以 V2 硬锁段丢失标注末尾 96–99 共 4 帧。')
    lines.append('')
    lines.append('## 3. 抽取产物')
    lines.append('')
    lines.append('```text')
    lines.append(f'{out_dir}/')
    lines.append('  npz_annotation/       精确人工标注段 [s_rel,e_rel]')
    lines.append('  videos_annotation/    对应检查视频(优先看这套,验证人工标注是否偏)')
    lines.append('  npz_v2lock/           V2 硬锁实际生效段 [s_rel,e_v2]')
    lines.append('  videos_v2lock/        对应检查视频(验证训练语义下实际锁到哪)')
    lines.append('  ATOM_SEGMENTS_MANIFEST.json')
    lines.append('```')
    lines.append('')
    lines.append('视频文件名与 clip 同名。两套视频均来自 `pipeline/out_elite/videos_raw`,')
    lines.append('未重新渲染、未改变速度;转身/起身 clip 的 2x 加速语义已经包含在 `videos_raw` 中。')
    lines.append('')
    lines.append('## 4. 原子段总表(21 条)')
    lines.append('')
    lines.append('| clip | 类型 | skill 绝对窗 | atom 绝对窗 | 相对标注段 [s,e] | 长度 | V2 [s,e] | 长度 | entry | interior | post | 检查视频 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|')
    for x in atom_entries:
        s, e = x['atom_window_rel_annotation']
        sv, ev = x['atom_window_rel_v2lock']
        roles = x['anchor_roles_v2']
        ann_vid = out_dir / 'videos_annotation' / f'{x["name"]}.mp4'
        v2_vid = out_dir / 'videos_v2lock' / f'{x["name"]}.mp4'
        video = f'[标注]({rel_link(doc_path, ann_vid)}) / [V2]({rel_link(doc_path, v2_vid)})'
        lines.append(
            f"| `{x['name']}` | {x['group']} | "
            f"{x['annotation_window_abs'][0]}–{x['annotation_window_abs'][1]} | "
            f"{x['atom_window_abs'][0]}–{x['atom_window_abs'][1]} | "
            f"[{s},{e}] | {x['atom_len_annotation']} | "
            f"[{sv},{ev}] | {x['atom_len_v2lock']} | "
            f"{fmt_range(roles['entry'])} | {fmt_range(roles['interior'])} | {fmt_range(roles['post'])} | {video} |"
        )
    lines.append('')
    lines.append('锚点编号 `Ak` 表示输出 clip 帧 `5k`;entry/interior/post 按 V2 生效端点 `e_v2` 划分。')
    lines.append('')
    lines.append('## 5. 无原子段 clip(8 条,全部锚点 free)')
    lines.append('')
    lines.append('| clip | 类型 | skill 绝对窗 | L | n_anchor |')
    lines.append('|---|---:|---:|---:|---:|')
    for x in free_entries:
        lines.append(
            f"| `{x['name']}` | {x['subtype']} | "
            f"{x['annotation_window_abs'][0]}–{x['annotation_window_abs'][1]} | "
            f"{x['L_annotated']} | {x['n_anchor']} |"
        )
    lines.append('')
    lines.append('## 6. 构建期校验')
    lines.append('')
    lines.append('脚本每次运行都会硬校验,失败即退出:')
    lines.append('')
    lines.append('- `videos_raw/<clip>.mp4` 帧数等于 `L_annotated`')
    lines.append('- pipeline npz 与 runtime library npz 的六个时间序列键逐元素一致')
    lines.append('- 输出 mp4 帧数等于闭区间长度 `end-start+1`')
    lines.append('- 输出 npz 的六个时间序列键首维等于闭区间长度')
    lines.append('- 原子段相对区间不越出 pre-padding 标注段')
    lines.append('- 所有 V2 生效端点不越出最后一个锚点')
    lines.append('')
    lines.append(f'本次覆盖: 29 个 ELITE clip,其中 21 条有原子段、8 条移动/姿态类无原子段。')

    doc_path.write_text('\n'.join(lines) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT, help='原子段产物输出目录')
    parser.add_argument('--doc', type=Path, default=DEFAULT_DOC, help='Markdown 台账输出路径')
    args = parser.parse_args()

    entries = load_entries()
    build_outputs(entries, args.out)
    write_doc(entries, args.out, args.doc)

    n_atom = sum(1 for x in entries if x['atom_window_abs'][0] is not None)
    print(f'atom clips: {n_atom}; free clips: {len(entries) - n_atom}')
    print(f'outputs: {args.out}')
    print(f'doc: {args.doc}')


if __name__ == '__main__':
    main()
