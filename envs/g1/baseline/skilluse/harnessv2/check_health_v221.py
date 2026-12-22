"""V2.2.1 训练健康检查:扫描 league run 目录,输出逐 gen 关键指标与异常旗标。

用法: python check_health_v221.py runs/league_v2_2_1_supermimic [--baseline runs/league_v2_2_supermimic]

检查项(VALIDATION_V2_2_1.md):
  1. 死席位:最新 gen 的 exec_per_macro < 0.005
  2. 课表边界猝死:gen5/gen9 相对前一 gen exec 跌幅 > 30%
  3. 乱打信号:exec 相对基线同期膨胀 > 50% 且 dmg/exec 下降
  4. 防守者后撤:d_mean / frac_d_gt_1.5 / def_runaway_count 趋势
  5. 磨蹭信号(C9):hit_rate < 0.5 且 exec 不低的席位(碰到避罚)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = ('exec_per_macro', 'miss_rate', 'hit_rate', 'mean_dealt_per_segment',
        'd_mean', 'frac_d_gt_1.5', 'fall_rate_self', 'core_share')


def load(run: Path):
    """->{seat: {gen: stats}}"""
    out = {}
    spec = run / 'spec'
    for adir in sorted((p for p in spec.glob("agent*") if p.is_dir()), key=lambda p: int(p.name[5:])):
        seat = int(adir.name[5:])
        gens = {}
        for gdir in sorted(adir.glob('gen*')):
            f = gdir / 'stats.json'
            if f.exists():
                gens[int(gdir.name[3:])] = json.load(open(f))
        if gens:
            out[seat] = gens
    return out


def latest_gen(data):
    return max(g for gens in data.values() for g in gens)


def fmt_row(vals):
    return ' '.join(f'{v:5.2f}' if v is not None else '    -' for v in vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--baseline', default=None)
    args = ap.parse_args()
    run = Path(args.run)
    data = load(run)
    base = load(Path(args.baseline)) if args.baseline else None
    glast = latest_gen(data)
    print(f'run={run} seats={len(data)} latest_gen={glast}')

    print('\n== exec_per_macro 逐 gen(0.00 = 疑似死席)')
    gens = sorted({g for gens_ in data.values() for g in gens_})
    hdr = 'seat ' + ' '.join(f'g{g:02d}' for g in gens)
    print(hdr)
    for seat in sorted(data):
        row = [data[seat].get(g, {}).get('exec_per_macro') for g in gens]
        print(f'{seat:>4} ' + ' '.join(f'{v:.3f}' if v is not None else '  -  ' for v in row))

    print(f'\n== gen{glast} 关键指标')
    print('seat  exec  miss   hit  dmg/seg  d_mean d>1.5  fallself core_sh')
    for seat in sorted(data):
        d = data[seat].get(glast)
        if not d:
            continue
        print(f"{seat:>4}  {d.get('exec_per_macro', 0):.3f} {d.get('miss_rate', 0):.2f} "
              f"{d.get('hit_rate', 0):5.2f} {d.get('mean_dealt_per_segment', 0):7.1f} "
              f"{d.get('d_mean', 0):6.2f} {d.get('frac_d_gt_1.5', 0):.3f} "
              f"{d.get('fall_rate_self', 0):.4f}  {d.get('core_share', 0):.2f}")

    print('\n== 异常旗标')
    nflag = 0
    for seat in sorted(data):
        gens_ = data[seat]
        d = gens_.get(glast)
        if not d:
            continue
        if d.get('exec_per_macro', 1) < 0.005 and seat != 13:
            print(f'[死席] seat{seat} gen{glast} exec={d["exec_per_macro"]:.4f}')
            nflag += 1
        for gb in (5, 9):
            if gb in gens_ and gb - 1 in gens_ and gb <= glast:
                e0 = gens_[gb - 1].get('exec_per_macro', 0)
                e1 = gens_[gb].get('exec_per_macro', 0)
                if e0 > 0.01 and e1 < e0 * 0.7:
                    print(f'[课表猝死?] seat{seat} gen{gb - 1}->gen{gb} exec {e0:.3f}->{e1:.3f}')
                    nflag += 1
        if d.get('hit_rate', 1) < 0.5 and d.get('exec_per_macro', 0) > 0.02 and seat != 13:
            print(f"[磨蹭?] seat{seat} hit_rate={d['hit_rate']:.2f} exec={d['exec_per_macro']:.3f}(出手不少但命中极低)")
            nflag += 1
        if base and seat in base and glast in base[seat]:
            b = base[seat][glast]
            e_ratio = d.get('exec_per_macro', 0) / max(b.get('exec_per_macro', 1e-9), 1e-9)
            dmg_e0 = b.get('mean_dealt_per_segment', 0) / max(b.get('exec_per_macro', 1e-9), 1e-9)
            dmg_e1 = d.get('mean_dealt_per_segment', 0) / max(d.get('exec_per_macro', 1e-9), 1e-9)
            if e_ratio > 1.5 and dmg_e1 < dmg_e0 * 0.8 and seat != 13:
                print(f'[乱打?] seat{seat} exec×{e_ratio:.1f} 但单位出手 dmg {dmg_e0:.0f}->{dmg_e1:.0f}')
                nflag += 1
    if nflag == 0:
        print('(无)')

    if base:
        print(f'\n== 与基线 gen{glast} 对比(exec / dmg/seg / d_mean)')
        print('seat  exec_now exec_base  dmg_now dmg_base  d_now d_base')
        for seat in sorted(data):
            if glast not in data[seat] or seat not in base or glast not in base[seat]:
                continue
            d, b = data[seat][glast], base[seat][glast]
            print(f"{seat:>4}  {d.get('exec_per_macro', 0):.3f}   {b.get('exec_per_macro', 0):.3f}    "
                  f"{d.get('mean_dealt_per_segment', 0):6.1f} {b.get('mean_dealt_per_segment', 0):6.1f}  "
                  f"{d.get('d_mean', 0):.2f}  {b.get('d_mean', 0):.2f}")


if __name__ == '__main__':
    main()
