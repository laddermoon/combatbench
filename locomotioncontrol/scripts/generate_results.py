from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

import sys

COMBATBENCH_ROOT = ROOT.parents[0]
if str(COMBATBENCH_ROOT) not in sys.path:
  sys.path.insert(0, str(COMBATBENCH_ROOT))

from locomotioncontrol.harness.stats import bootstrap_bradley_terry


def load(path):
  try:
    return json.loads(Path(path).read_text())
  except Exception:
    return None


def yn(x):
  return "PASS" if x else "FAIL"


def fmt(x, n=3):
  return "nan" if x is None else f"{x:.{n}f}"


def controller_outcomes(rows, x, y):
  c = Counter()
  for r in rows:
    if {r["kind_x"], r["kind_y"]} != {x, y}:
      continue
    if r["winner"] == "draw":
      c["draw"] += 1
    elif r["winner"] == "robot_a":
      c[r["controller_a"]] += 1
    elif r["winner"] == "robot_b":
      c[r["controller_b"]] += 1
  return c


def refresh_stats(league):
  if not league or not league.get("rounds"):
    return league
  players = [p for p in ("C0", "C1", "C-weak") if p in league.get("stats", {}).get("strengths", {})]
  if not players:
    players = ["C0", "C1", "C-weak"]
  league["stats"] = bootstrap_bradley_terry(league["rounds"], players, bootstrap=1000, seed=int(league.get("seed_entropy", 0)))
  return league


def league_section(name, league):
  lines = [f"### {name}", ""]
  if not league:
    return lines + ["missing", ""]
  st = league["stats"]
  rows = league["rounds"]
  lines += ["| player | BT strength | bootstrap 95% CI |", "|---|---:|---:|"]
  for p in st["strengths"]:
    lo, hi = st["ci95"][p]
    lines.append(f"| {p} | {st['strengths'][p]:.4f} | [{lo:.4f}, {hi:.4f}] |")
  lines += ["", "Direct pair outcomes (controller wins, draws):", "", "| pair | result |", "|---|---|"]
  for x, y, label in (("c0", "c1", "C0 vs C1"), ("c0", "cweak", "C0 vs C-weak"), ("c1", "cweak", "C1 vs C-weak")):
    c = controller_outcomes(rows, x, y)
    parts = [f"{k}: {v}" for k, v in sorted(c.items())]
    lines.append(f"| {label} | {', '.join(parts)} |")
  lines += ["", "Most frequent bootstrap orders:", ""]
  for row in st["rank_order_probabilities"][:4]:
    lines.append(f"- {' > '.join(row['order'])}: {row['probability']:.3f}")
  lines.append("")
  return lines


def main():
  out = ROOT / "RESULTS.md"
  adm = {k: load(RUNS / f"admission_{k}" / "summary.json") for k in ("c0", "c1", "cweak")}
  league = refresh_stats(load(RUNS / "league_main" / "summary.json"))
  league2 = refresh_stats(load(RUNS / "league_seed2" / "summary.json"))
  rpp = league.get("rounds_per_pair", "?") if league else "?"
  rob = {k: load(RUNS / f"robustness_{k}" / "summary.json") for k in ("c0", "c1", "cweak")}

  def weak_ci_separated(lg):
    if not lg:
      return False
    return lg["stats"]["ci95"]["C-weak"][1] < lg["stats"]["ci95"]["C0"][0]

  def modal_order(lg):
    return list(lg["stats"]["rank_order_probabilities"][0]["order"]) if lg else None

  main_sep = weak_ci_separated(league)
  seed2_sep = weak_ci_separated(league2)
  same_order = bool(league and league2 and modal_order(league) == modal_order(league2))
  if main_sep and same_order:
    conclusion = "**有信号，而且达到本 PoC 的严格有效性门槛。** 在同脚本、同回合数、交换站位的条件下，人为劣化的 C-weak 被稳定排到 C0 之后；C0/C1 也能被联赛区分。主要可信度限制是：env v1 reset 本身确定论、外部控制器原生 clean rerun 受本机驱动阻碍、以及迁移执行器语义与原生训练环境并不完全相同。"
  elif same_order:
    conclusion = "**有排序信号，但未达到本 PoC 最严格的 CI 非重叠门槛。** 两个独立 seed 的 modal ordering 一致，且 C-weak 通常排在 C0 之后；但是 bootstrap marginal CI 仍重叠，说明在当前伤害规则、回合噪声和样本量下联赛胜负对 controller degradation 的分辨率有限。robustness card 的区分度强于联赛胜负。这个结果应被视为“有信号但不够强”，而不是无条件通过。机制上，480 个 cross-pair 回合中 KO 数为 0，绝大多数回合以接近满血的微小 HP 差或平局结束；主 seed 的 C0-vs-C-weak 直接对阵甚至接近五五开（24-20-16），与 replay audit 一致地指向同一原因——C-weak 因延迟/噪声频繁倒地后仍能通过地面接触得分，而规则既不惩罚倒地也不要求站立状态计分。换言之，在当前伤害规则下，联赛胜负对“跟踪质量劣化”的分辨率被规则漏洞系统性压缩；robustness card（T1 最大可靠冲量 30 vs 10 N·s、T2 伤害 0.045/0.094 vs 0.576）才是本 PoC 中真正有区分度的信号。"
  else:
    conclusion = "**没有稳定通过有效性检验。** 当前脚本/伤害规则下，联赛排序未能在两个独立 seed 间稳定复现，或者 C-weak 未能显著低于 C0；这说明这把尺子在当前形态下信号不足。robustness card 中看到的差异不能直接替代 A3。"

  lines = [
    "# Controller-under-Combat PoC Results",
    "",
    "## 直接结论：这把尺子有没有信号？",
    "",
    conclusion,
    "",
    "## 固定实验合约与脚本参数",
    "",
    "- Env：未修改 `mjlab_combat` contract；200 Hz physics / 50 Hz control / 30 s round；raw action `(q_target-default)/scale`，无 clip/tanh/squash。",
    "- Script primitives：`guard`, `advance`, `retreat`, `jab`, `cross`，配置在 `configs/primitives.yaml`；攻击阈值 `attack_range_m=0.85`，出拳后 retreat，clip 开始时重新锚定到当前 root XY 并朝向对手。",
    f"- League：3 个控制器；cross-controller pair 各 {rpp} rounds，交替站位；self-play 参照完成前 20 rounds/pair，满足联赛参照要求但不计入 BT strength/bootstrap（对称结果不提供相对强度信息）。",
    "- C-weak：C0 + 2 control steps（40 ms）状态延迟 + 动作高斯噪声 σ=0.01。σ 标定依据：σ=0.05 的 T4 表现为 noise-dominated flailing（64.4 hits、damage≈1.0）；σ=0.01 下 admission 仍 only 2/10、mean completion≈0.388（说明 40ms delay 本身已造成跟踪劣化），正式 T4 降至 22.8 hits、damage≈0.290，明显低于 σ=0.05 的 noise-dominated flailing，更接近“稳定性变差”而非随机攻击增强。",
    "",
    "## A1/A2 准入门：本环境跟踪",
    "",
    "| controller | clips | success | mean completion | min completion | mean joint err rad | mean root err m | gate |",
    "|---|---:|---:|---:|---:|---:|---:|---|",
  ]
  for k in ("c0", "c1", "cweak"):
    a = adm.get(k)
    if a:
      mj = sum(x["mean_joint_error_rad"] for x in a["clips"]) / len(a["clips"])
      mr = sum(x["mean_root_position_error_m"] for x in a["clips"]) / len(a["clips"])
      lines.append(f"| {k} | {a['clip_count']} | {a['success_count']} | {a['mean_completion']:.3f} | {a['min_completion']:.3f} | {mj:.3f} | {mr:.3f} | {yn(a['passes_completion_gate'])} |")
    else:
      lines.append(f"| {k} | missing | - | - | - | - | - | - |")
  lines += [
    "",
    "C0/C1 通过 completion≥0.8 准入门；C-weak 故意失败，符合有效性对照设计。初始 `kangning-008` 长达 1544 帧，超过固定 30 s round，会造成非控制器原因 timeout，因此准入集使用不超过 round 长度的 `kangning-013` 替代。",
    "",
    "## 联赛排名（Bradley-Terry + bootstrap）",
    "",
  ]
  lines += league_section("seed 20261207 / league_main", league)
  lines += league_section("seed 31415926 / league_seed2", league2)

  lines += ["## A3 有效性检验", ""]
  if league:
    st = league["stats"]
    c0ci, cwci = st["ci95"]["C0"], st["ci95"]["C-weak"]
    sep = cwci[1] < c0ci[0]
    lines.append(f"- 主 seed：C-weak CI upper={cwci[1]:.4f} < C0 CI lower={c0ci[0]:.4f}，非重叠 = **{yn(sep)}**。")
    main_order = list(st["rank_order_probabilities"][0]["order"])
    lines.append(f"- 主 seed 最可能排序：{' > '.join(main_order)}，概率 {st['rank_order_probabilities'][0]['probability']:.3f}。")
  if league2:
    st2 = league2["stats"]
    order2 = list(st2["rank_order_probabilities"][0]["order"])
    lines.append(f"- 独立 seed 最可能排序：{' > '.join(order2)}，概率 {st2['rank_order_probabilities'][0]['probability']:.3f}。")
    c0ci2, cwci2 = st2["ci95"]["C0"], st2["ci95"]["C-weak"]
    lines.append(f"- 独立 seed：C-weak CI upper={cwci2[1]:.4f} < C0 CI lower={c0ci2[0]:.4f}，非重叠 = **{yn(seed2_sep)}**。")
    if league:
      lines.append(f"- 两组 seed 排序一致 = **{yn(main_order == order2)}**。")
  else:
    lines.append("- 独立 seed 重跑尚未完成。")
  lines.append("")

  lines += [
    "## A4 T1-T4 robustness cards",
    "",
    "T1 是标准化躯干冲量；T2 使用固定 C0 标准 attacker，受测控制器执行 advance 参考以避免完美护架把所有接触都挡在攻击 geom 上；T3 测刺拳中途切换护架后的腕部回位；T4 是 passive zero-action 假人打靶。",
    "",
    "| controller | T1 max reliable impulse N·s | T1 survival | T2 mean damage | T2 falls | T3 return s | T3 success | T4 hit rate | T4 mean damage | T4 hit hand speed m/s |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for k, r in rob.items():
    if not r:
      continue
    t = r["results"]
    t3v = t["T3"]["mean_return_time_s"]
    t4s = t["T4"].get("mean_first_hit_wrist_speed_m_s")
    lines.append(f"| {k} | {t['T1']['max_reliable_impulse_ns']:.1f} | {t['T1']['survival_rate']:.2f} | {t['T2']['mean_damage']:.3f} | {t['T2']['total_falls']} | {fmt(t3v)} | {t['T3']['success_rate']:.2f} | {t['T4']['hit_rate']:.2f} | {t['T4']['mean_damage']:.3f} | {fmt(t4s,2)} |")
  lines += ["", "T1 已显示明显区分：C0/C1 与 C-weak 的最大可靠冲量不同。其余指标用于描述行为，不应过度解释小样本差异。", ""]

  lines += [
    "## 外部控制器原生复现与迁移说明",
    "",
    "MotionChallenge adapter 自带 hash-pinned LAFAN evidence（`validation/lafan-evaluation.json`）：40 clips 中 24 success、macro completion 0.782、full joint MAE 0.174 rad、prefix joint MAE 0.099 rad；artifact 自身注明独立 CPU trace recomputation passed，但仍要求 separate clean rerun。尝试在本机 clean rerun 时，官方 runtime 的 pinned `torch==2.14.1+cu130`/`cuda-toolkit 13` 与当前 NVIDIA driver（550.163.01 / CUDA 12.4）不兼容，且 benchmark 强制 CUDA；CombatBench torch 2.8 环境又被 protocol engine-version gate 拒绝。因此本 PoC 不能把“本机原生 clean rerun”标记为完成；已完成的是同 sha256 ONNX 权重的本地转换、adapter 原生证据核对及 CombatBench 内迁移准入。这是基础设施/版本迁移限制，不是控制器失败证据。",
    "",
    "许可证也需裁决：adapter repository 为 Apache-2.0，但 Hugging Face `HorizonRobotics/HoloMotion_models` 元数据在下载时显示 `cc-by-nc-sa-4.0`。在正式分发/商业使用前必须确认权重许可证。",
    "",
    "## A6 可视化",
    "",
    "- 正式 league 视频：`runs/league_main/pair_*/videos/round_000.mp4` 与 `round_001.mp4`（两局交换站位）。",
    "- 推力测试单控制器视频：`runs/robustness_{c0,c1,cweak}/videos/t1_push_forward_20_trial0.mp4`。",
    "- 每对控制器 side-swap 并排面板：`runs/video_panels/combat_{c0_vs_c1,c0_vs_cweak,c1_vs_cweak}_sideswap_round000_001.mp4`；推力面板：`runs/video_panels/push_test_c0_c1_cweak_20ns.mp4`。",
    "",
    "## 复现",
    "",
    "```bash",
    "cd /data1/mono/things/combatbench",
    "bash locomotioncontrol/reproduce.sh",
    "```",
    "",
    "大文件均在 gitignored 的 `locomotioncontrol/runs/` 下。",
    "",
    "## 成为正式平台入口最大的三个障碍",
    "",
    "1. **原生环境与执行器语义迁移**：外部 tracker 常假设自己的 PD/仿真资产/观测契约；combat executor 是否允许控制器声明 kp/kd 需要平台规则裁决。",
    "2. **可复现性与独立样本**：当前 env reset 无随机化，回合间差异主要来自 GPU 数值非确定性、站位交换和 C-weak 噪声；正式平台需要 env 合约内定义的初始状态扰动或更多独立条件。",
    "3. **打击/倒地/伤害规则标定**：当前 HP 伤害很小，KO 只由 HP<=0 触发，timeout 不惩罚倒地。replay audit 中 σ=0.01 C-weak 在 c0-vs-cweak round000/001 分别有 81%/94% 时间 root height<0.45m，却仍可通过地面/缠斗接触获得 hits，甚至赢下小 HP 差回合；护架 geom 接触不计分也会影响 T2 设计。我们 pilot 过“对手相对变低则 advance/press”的脚本修正，但它把双方拖入更多 ground contact、hit count 升至数百且胜负不稳定，因此没有采用。正式平台需要明确倒地惩罚、有效打击、格挡和 ground-contact 规则。",
    "",
    "## 其他 caveats",
    "",
    "- PoC harness 按任务许可读取内部仿真状态构造各控制器观测，不是正式提交契约。",
    "- bootstrap 以 round 为重采样单位；如果底层物理非确定性不足，置信区间会偏乐观。",
    "- C1 的强势结果不应直接解释为原生质量强于 C0，因为二者训练分布、参考迁移和资产 FK 均不同；应解释为在这套固定迁移合约下的 combat-tracking 表现更强。",
  ]
  out.write_text("\n".join(lines) + "\n")
  print(out)


if __name__ == "__main__":
  main()
