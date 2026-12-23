"""代际 payoff 矩阵分析:单调演进 vs 循环克制判定报告。"""
import sys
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

HERE = Path(__file__).parent
RUN = HERE / 'runs/rslrl_v4_nocap_1210_180646'
OUT = HERE / 'GEN_EVOLUTION_ANALYSIS.md'


def main():
    d = _load_npz_validated(RUN / 'gen_matrix.npz')
    M, D, T, W, names = d['M'], d['D'], d['T'], d['W'], list(d['names'])
    n = len(names)
    gens = [int(x) for x in names]

    # ---- 1) 每代实力评分:对所有其他代的场均净伤害 ----
    rating = np.zeros(n)
    for i in range(n):
        others = [M[i, j] for j in range(n) if j != i]
        rating[i] = np.mean(others)

    # 单调性:评分与代际的 Spearman 秩相关(手写,无 scipy 依赖)
    def _rank(x):
        order = np.argsort(x)
        r = np.empty(len(x)); r[order] = np.arange(len(x))
        return r
    rg, rr = _rank(np.array(gens, dtype=float)), _rank(rating)
    rg = (rg - rg.mean()) / (rg.std() + 1e-12)
    rr = (rr - rr.mean()) / (rr.std() + 1e-12)
    rho = float((rg * rr).mean())
    # t 近似 p 值
    df = n - 2
    tstat = rho * np.sqrt(df / max(1e-12, 1 - rho ** 2))
    import math
    pval = math.erfc(abs(tstat) / math.sqrt(2))  # 粗近似(正态),量级可信

    # ---- 2) 传递性违例检测:找循环 i>j>k>i(净伤害>0.1 视为有效击败) ----
    THR = 0.1
    beats = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and M[i, j] > THR:
                beats[i, j] = True
    cycles = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if len({i, j, k}) < 3:
                    continue
                if beats[i, j] and beats[j, k] and beats[k, i]:
                    c = tuple(sorted((i, j, k)))
                    if c not in [x[0] for x in cycles]:
                        cycles.append((c, (i, j, k)))

    # ---- 3) 邻代对线:gen i vs gen i+1(v1 的训练对) ----
    adj = [(i, M[i + 1, i]) for i in range(n - 1)]  # 新一代打老一代的净伤害

    # ---- 4) 对角线自检 ----
    diag = [M[i, i] for i in range(n)]

    # ---- 可视化 ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    im = axes[0].imshow(M, cmap='RdBu_r', vmin=-2, vmax=2)
    axes[0].set_xticks(range(n), [f'g{x}' for x in names], rotation=45)
    axes[0].set_yticks(range(n), [f'g{x}' for x in names])
    axes[0].set_xlabel('对手(gen_j)'); axes[0].set_ylabel('行(gen_i)')
    axes[0].set_title('payoff 矩阵 M[i,j] = gen_i 净伤害(蓝=行胜)')
    for i in range(n):
        for j in range(n):
            axes[0].text(j, i, f'{M[i,j]:.1f}', ha='center', va='center', fontsize=7)
    plt.colorbar(im, ax=axes[0])
    axes[1].plot(gens, rating, 'o-', label='场均净伤害(评分)')
    axes[1].set_xlabel('世代'); axes[1].set_ylabel('评分')
    axes[1].set_title(f'代际实力曲线 (Spearman rho={rho:.2f}, p={pval:.1e})')
    axes[1].grid(alpha=0.3)
    axes[1].axhline(0, color='k', lw=0.5)
    plt.tight_layout()
    png = RUN / 'gen_matrix.png'
    plt.savefig(png, dpi=130)

    # ---- 报告 ----
    lines = []
    lines.append('# v1 代际进化分析:单调变强 vs 循环克制\n')
    lines.append(f'数据: {RUN.name} 的 11 代冻结快照(gen001= u300 .. gen011 = u3300),')
    lines.append(f'循环对战 11x11=121 对,每对 64 envs x 300 macro 步(30s),')
    lines.append(f'M[i,j] = gen_i 持 robot_a vs gen_j 持 robot_b 的场均净伤害(HP)。\n')
    lines.append(f'![matrix]({png.name})\n')
    lines.append('## 1. 总体判定\n')
    lines.append(f'- **Spearman 秩相关(世代 vs 实力评分): rho = {rho:.3f} (p = {pval:.1e})**')
    lines.append(f'- 传递性循环(i>j>k>i, 阈值净伤害>{THR}): **{len(cycles)} 组**')
    lines.append(f'- 对角线自检(镜像局应≈0): mean {np.mean(np.abs(diag)):.3f} max {max(np.abs(diag)):.3f}\n')
    if rho > 0.8 and not cycles:
        verdict = '**单向演进主导**:实力随代际近似单调上升,未检出循环克制。'
    elif cycles:
        verdict = f'**存在循环克制**:发现 {len(cycles)} 组三元循环,进化非纯单向。'
    else:
        verdict = '**弱单调**:趋势向上但有显著噪声/平台。'
    lines.append(f'判定: {verdict}\n')
    lines.append('## 2. 每代评分(对所有其他代的场均净伤害)\n')
    lines.append('| 世代 | 评分 | 解读 |')
    lines.append('|---|---|---|')
    for i in range(n):
        lines.append(f'| gen{names[i]} (u{int(names[i])*300}) | {rating[i]:+.3f} | {""}|')
    lines.append('')
    lines.append('## 3. 邻代对线(新 vs 旧,训练时的真实配对)\n')
    lines.append('| 对线 | 新一代净伤害 |')
    lines.append('|---|---|')
    for i, v in adj:
        lines.append(f'| gen{names[i+1]} vs gen{names[i]} | {v:+.3f} |')
    lines.append('')
    lines.append('## 4. 循环克制明细\n')
    if cycles:
        for c, (i, j, k) in cycles[:20]:
            lines.append(f'- gen{names[i]} 胜 gen{names[j]}({M[i,j]:+.2f}),gen{names[j]} 胜 gen{names[k]}({M[j,k]:+.2f}),gen{names[k]} 胜 gen{names[i]}({M[k,i]:+.2f})')
    else:
        lines.append('未检出三元循环。')
    lines.append('')
    lines.append('## 5. 原始矩阵 M[i,j](净伤害 HP)\n')
    lines.append('| |' + '|'.join(f'g{x}' for x in names) + '|')
    lines.append('|---|' * (n + 1))
    for i in range(n):
        lines.append(f'|g{names[i]}|' + '|'.join(f'{M[i,j]:+.2f}' for j in range(n)) + '|')

    OUT.write_text('\n'.join(lines))
    print('报告:', OUT)
    print(f'Spearman rho={rho:.3f} p={pval:.1e}  cycles={len(cycles)}  diag_maxabs={max(np.abs(diag)):.3f}')
    print('评分:', [f'g{names[i]}:{rating[i]:+.2f}' for i in range(n)])


if __name__ == '__main__':
    main()
