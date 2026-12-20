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
    ('knockdowns_per_min', '防守者倒地次数/分钟', '{:.3f}'),
    ('exec_per_min', '出手次数/分钟', '{:.2f}'),
    ('d_mean', '平均距离(m)', '{:.2f}'),
)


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
    lines = ['# 跨 tracker 攻防对战评估(V2.2 策略)', '',
             f'配对数 {len(data)};每配对 13 攻击席位 × {next(iter(data.values()))["nenv"]} 固定种子 env × '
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
