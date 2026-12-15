"""Aggregate GenCoord-vs-vendor Harness V1 comparison artifacts.

Inputs are produced by the pipeline orchestrators.  The script deliberately does
not mutate vendor baseline directories; vendor re-evaluation uses /tmp symlinked
policy copies.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
SCRIPTS = HERE.parents[2] / 'scripts'
OUT = HERE / 'SMFULL_COMPARISON.md'


def load(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return None


def pct(x):
    return f'{100*x:.1f}%'


def main():
    vendor_spec = load('/tmp/vendor_spec_eval/specialist_gate_summary.json')
    new_spec = load(SCRIPTS / 'runs/spec_smfull_v1/specialist_gate_summary.json')
    vendor_meta = load('/tmp/vendor_meta_eval_summary.json')
    new_meta = load(SCRIPTS / 'runs/meta_smfull_v1/eval_summary.json')

    missing = []
    if vendor_spec is None: missing.append('/tmp/vendor_spec_eval/specialist_gate_summary.json')
    if new_spec is None: missing.append(str(SCRIPTS / 'runs/spec_smfull_v1/specialist_gate_summary.json'))
    if new_meta is None: missing.append(str(SCRIPTS / 'runs/meta_smfull_v1/eval_summary.json'))
    # Vendor meta re-eval may lag; fall back to the frozen v1 reported values only
    # so the report can still label the source explicitly.
    vendor_meta_fallback = vendor_meta is None
    if vendor_meta_fallback:
        vendor_meta = {'aggregate': {'winrate': 0.56, 'dealt_per_ep': 0.689, 'taken_per_ep': 0.456,
                                     'net_mean': 0.232, 'wins': 281, 'losses': 74, 'draws': 149,
                                     'episodes': 504}}
    if missing:
        print('missing inputs:', *missing, sep='\n  ', file=sys.stderr)
        return 2

    va = vendor_meta['aggregate']
    na = new_meta['aggregate']
    lines = [
        '# GenCoord vs vendor amass344 Harness V1 对照',
        '',
        '> vendor specialist/meta 使用 `tracker=vendor` 复评；GenCoord 使用 `tracker=gencoord`。',
        '> 两者均使用修正后的 masked stochastic opponent inference。vendor meta 若使用冻结报告回退值，会单独标注。',
        '',
        '## Specialist gate',
        '',
        '| metric | vendor spec_v2 | GenCoord spec_smfull_v1 | delta |',
        '|---|---:|---:|---:|',
        f"| mean dealt/ep | {vendor_spec['avg_dealt']:.3f} | {new_spec['avg_dealt']:.3f} | {new_spec['avg_dealt']-vendor_spec['avg_dealt']:+.3f} |",
        f"| zero-damage attackers | {vendor_spec['zero_damage_count']}/20 | {new_spec['zero_damage_count']}/20 | {new_spec['zero_damage_count']-vendor_spec['zero_damage_count']:+d} |",
        f"| zero-damage seats | {vendor_spec['zero_damage_agents']} | {new_spec['zero_damage_agents']} | — |",
        '',
        '## Meta policy vs frozen specialist pool',
        '',
        '| metric | vendor meta_spec_v1 | GenCoord meta_smfull_v1 | delta |',
        '|---|---:|---:|---:|',
        f"| winrate | {pct(va['winrate'])} | {pct(na['winrate'])} | {100*(na['winrate']-va['winrate']):+.1f} pp |",
        f"| W/L/D | {va['wins']}/{va['losses']}/{va['draws']} | {na['wins']}/{na['losses']}/{na['draws']} | — |",
        f"| dealt/ep | {va['dealt_per_ep']:.3f} | {na['dealt_per_ep']:.3f} | {na['dealt_per_ep']-va['dealt_per_ep']:+.3f} |",
        f"| taken/ep | {va['taken_per_ep']:.3f} | {na['taken_per_ep']:.3f} | {na['taken_per_ep']-va['taken_per_ep']:+.3f} |",
        f"| net/ep | {va['net_mean']:.3f} | {na['net_mean']:.3f} | {na['net_mean']-va['net_mean']:+.3f} |",
    ]
    if 'switch_per_ep' in va and 'switch_per_ep' in na:
        lines += [
            f"| switch rate | {va['switch_per_ep']:.3f} | {na['switch_per_ep']:.3f} | {na['switch_per_ep']-va['switch_per_ep']:+.3f} |",
            f"| avg persist | {va['avg_persist']:.2f} | {na['avg_persist']:.2f} | {na['avg_persist']-va['avg_persist']:+.2f} |",
        ]
    if vendor_meta_fallback:
        lines += ['', '**注意：** vendor meta 行使用 RUNBOOK 冻结报告值（未重跑）；GenCoord 行为本次重跑值。']
    else:
        lines += ['', 'vendor meta 行同样为本次 masked-correct 口径重评结果。']

    lines += ['', '## GenCoord per-seat meta results', '',
              '| seat | role | net | dealt | taken | W/L/D |', '|---:|---|---:|---:|---:|---|']
    for seat, r in sorted(new_meta['per_seat'].items(), key=lambda kv: int(kv[0][4:])):
        lines.append(f"| {seat} | {r.get('role','')} | {r['net_mean']:+.3f} | {r['dealt_per_ep']:.3f} | "
                     f"{r['taken_per_ep']:.3f} | {r['wins']}/{r['losses']}/{r['draws']} |")
    OUT.write_text('\n'.join(lines) + '\n')
    print(f'wrote {OUT}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
