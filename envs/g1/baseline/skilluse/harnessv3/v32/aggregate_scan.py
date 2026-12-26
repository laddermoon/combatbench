"""SkillAdapter 扫描产物聚合:per-cell 测量向量 + 学习曲线形态。

测量语义(SKILL_ADAPTER.md §3.3):低分=强信号(基础能力不足),
高分=弱信号(能用,不外推穿透力)。本脚本只做事实聚合,不做排行判决。
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from runtime.strike import ATTACK_CLIPS


def parse_log(path: Path) -> dict:
    log = path.read_text()
    def series(name):
        return [float(x) for x in re.findall(rf'/adapter/{name}: ([-\d.]+)', log)]
    out = {
        'updates': len(re.findall('Learning time', log)),
        'ep_rew': series('ep_rew'),
        'settle_per_ep': series('settle_per_ep'),
        'settle_per_kmacro': series('settle_per_kmacro'),
        'locked_frac': series('locked_frac'),
        'fell_self_rate': series('fell_self_rate'),
        'fell_opp_rate': series('fell_opp_rate'),
        'ch_face_per_ep': series('ch_face_per_ep'),
        'ch_dist_per_ep': series('ch_dist_per_ep'),
        'ch_idle_per_ep': series('ch_idle_per_ep'),
        'done': 'DONE' in log,
    }
    return out


def curve_shape(xs):
    """学习曲线形态刻画:末段均值/峰值/拐点 update 分数。"""
    if len(xs) < 4:
        return {'final': xs[-1] if xs else None}
    n = len(xs)
    return {
        'final': xs[-1],
        'q25': xs[n // 4], 'q50': xs[n // 2], 'q75': xs[3 * n // 4],
        'monotone_tail': xs[-1] > xs[n // 2],
    }


def main():
    rows = []
    for log in sorted(HERE.glob('adapter_*.log')):
        name = log.stem.replace('adapter_', '')
        if name == 'valid_jab':
            continue
        d = parse_log(log)
        rows.append((name, d))
    print(f'{"skill":<16} {"upd":>4} {"ep_rew":>8} {"settle/ep":>10} {"lock%":>6} '
          f'{"fellS":>6} {"fellO":>6} {"face/ep":>8} {"dist/ep":>8} {"idle/ep":>8}')
    for name, d in rows:
        def last(key, scale=1.0):
            return f'{d[key][-1] * scale:.2f}' if d[key] else '-'
        print(f'{name:<16} {d["updates"]:>4} {last("ep_rew"):>8} '
              f'{last("settle_per_ep"):>10} {last("locked_frac", 100):>6} '
              f'{last("fell_self_rate"):>6} {last("fell_opp_rate"):>6} '
              f'{last("ch_face_per_ep"):>8} {last("ch_dist_per_ep"):>8} {last("ch_idle_per_ep"):>8}')
    # 曲线形态:仍陡升的 cell 标注(预算不足嫌疑,SKILL_ADAPTER §6-2)
    print()
    for name, d in rows:
        if d['ep_rew']:
            sh = curve_shape(d['ep_rew'])
            rising = sh.get('monotone_tail')
            tail_slope = (d['ep_rew'][-1] - d['ep_rew'][len(d['ep_rew']) // 2]) if len(d['ep_rew']) > 2 else 0
            flag = 'STILL-RISING(预算或不足)' if rising and tail_slope > 5 else ''
            if flag:
                print(f'{name}: {flag} (half→final {tail_slope:+.1f})')


if __name__ == '__main__':
    main()
