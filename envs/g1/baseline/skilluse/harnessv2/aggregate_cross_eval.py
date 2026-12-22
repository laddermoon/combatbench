"""汇总跨 tracker 评估:读 pairs/*/stats.json,输出 summary.md + matrix.json。

矩阵行 = 攻击者 tracker,列 = 防守者 tracker,对角线 = 自对战基线。
每格 = 13 个攻击席位的均值(逐席位明细在后面的分表)。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = (
    ('hit_points_per_min', '命中得分/分钟(越高=攻击者越强/防守者越弱)', '{:.2f}'),
    ('hit_rate', '有效命中率 = 1 - miss率(完结执行口径)', '{:.2f}'),
    ('core_share', '核心命中占比', '{:.2f}'),
    ('total_score_per_round', '单局(≤30s)命中总分(不含 KO 的 100 分)', '{:.2f}'),
    ('total_score_with_ko_per_round', '单局总分(含 KO=100)', '{:.2f}'),
    ('ko_rate', 'KO 率(防守者倒地即终止,每局)', '{:.3f}'),
    ('ko_time_mean_s', 'KO 平均发生时刻(秒,仅 KO 局)', '{:.1f}'),
    ('survival_s_mean', '平均局长(秒,KO 提前结束)', '{:.1f}'),
    ('exec_per_min', '出手次数/分钟', '{:.2f}'),
    ('d_mean', '平均距离(m)', '{:.2f}'),
    ('graze_rate', '磨蹭率 = 碰到但未过阈(不得分不罚)执行占比', '{:.2f}'),
)


def pooled_pass(seats, part):
    """全席位 pooled 过阈率:sum(hit_steps)/sum(touch_steps)。"""
    h = sum((s.get('hit_steps_by_part') or {}).get(part, 0.0) for s in seats.values())
    t = sum((s.get('touch_steps_by_part') or {}).get(part, 0.0) for s in seats.values())
    return h / t if t > 0 else None


def seat_mean(seats, key):
    vals = [v[key] for v in seats.values() if v.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def fmt(x, f):
    return '-' if x is None else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    data = {}
    for p in sorted((root / 'pairs').glob('*/stats.json')):
        d = json.load(open(p))
        data[(d['atk_tracker'], d['def_tracker'])] = d
    trackers = sorted({k[0] for k in data} | {k[1] for k in data})
    lines = ['# 跨 tracker 攻防对战评估(V2.2 策略;双方站立开局,防守者倒地即 KO,每局 ≤30s)', '',
             f'配对数 {len(data)};每配对 13 攻击席位 × {next(iter(data.values()))["nenv"]} 不同种子 env × '
             f'{next(iter(data.values()))["macros"]} macro。行=攻击者 tracker,列=防守者 tracker,对角线=自对战。', '']
    matrix = {}
    for key, title, f in METRICS:
        lines += [f'## {title}', '', '| 攻击\\防守 | ' + ' | '.join(trackers) + ' |',
                  '|---|' + '---|' * len(trackers)]
        matrix[key] = {}
        for a in trackers:
            row = []
            for dft in trackers:
                d = data.get((a, dft))
                v = seat_mean(d['seats'], key) if d else None
                matrix[key][f'{a}|{dft}'] = v
                row.append(fmt(v, f))
            lines.append(f'| **{a}** | ' + ' | '.join(row) + ' |')
        lines.append('')
    lines += ['## 跨 tracker 综合(仅非对角线,命中得分/分钟)', '', '| tracker | 作为攻击者(均值,越高越强) | 作为防守者(被打均值,越低越强) |',
              '|---|---|---|']
    for t in trackers:
        atk = [matrix['hit_points_per_min'][f'{t}|{o}'] for o in trackers if o != t
               and matrix['hit_points_per_min'].get(f'{t}|{o}') is not None]
        dfn = [matrix['hit_points_per_min'][f'{o}|{t}'] for o in trackers if o != t
               and matrix['hit_points_per_min'].get(f'{o}|{t}') is not None]
        lines.append(f'| {t} | {fmt(sum(atk) / len(atk) if atk else None, "{:.2f}")} | '
                     f'{fmt(sum(dfn) / len(dfn) if dfn else None, "{:.2f}")} |')
    # ---- 部位过阈率( pooled 全席位:hit_steps/touch_steps ) ----
    for part in ('foot', 'shin', 'hand'):
        key = f'pass_rate_{part}'
        lines += [f'## {part} 过阈率(hit_steps/touch_steps,全席位 pooled)', '',
                  '| 攻击\\防守 | ' + ' | '.join(trackers) + ' |',
                  '|---|' + '---|' * len(trackers)]
        matrix[key] = {}
        for a in trackers:
            row = []
            for dft in trackers:
                d = data.get((a, dft))
                v = pooled_pass(d['seats'], part) if d else None
                matrix[key][f'{a}|{dft}'] = v
                row.append(fmt(v, '{:.2f}'))
            lines.append(f'| **{a}** | ' + ' | '.join(row) + ' |')
        lines.append('')
    # ---- 防守者动作分布(时间占比,每配对全席位 pooled) ----
    lines += ['## 防守者动作时间占比(每格取占比最高的 5 类)', '']
    for (a, dft), d in sorted(data.items()):
        pooled = {}
        for s in d['seats'].values():
            for k, v in (s.get('defender_action_share') or {}).items():
                pooled[k] = pooled.get(k, 0.0) + v
        nt = max(len(d['seats']), 1)
        top = sorted(pooled.items(), key=lambda kv: -kv[1])[:5]
        lines.append(f'- {a}→{dft}: ' + ', '.join(f'{k} {v / nt:.2f}' for k, v in top))
    lines.append('')
    lines += ['', '## 逐席位明细:命中得分/分钟(行=攻击 tracker→防守 tracker,列=席位)', '',
              '| 配对 | ' + ' | '.join(f's{i}' for i in range(13)) + ' |', '|---|' + '---|' * 13]
    for (a, dft), d in sorted(data.items()):
        cells = [fmt(d['seats'].get(str(i), {}).get('hit_points_per_min'), '{:.1f}') for i in range(13)]
        lines.append(f'| {a}→{dft} | ' + ' | '.join(cells) + ' |')
    (root / 'summary.md').write_text('\n'.join(lines) + '\n')
    json.dump(matrix, open(root / 'matrix.json', 'w'), indent=1)
    print(f'[aggregate] {len(data)} pairs -> {root}/summary.md')


if __name__ == '__main__':
    main()
