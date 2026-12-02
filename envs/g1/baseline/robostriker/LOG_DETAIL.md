# RoboStriker MJLab 移植 Detail Log

## [2026-12-03 00:29] 启动 Phase0 数据/索引/坐标对齐验证

**Why:** 用户确认开工，并确认采用 MJLab/rsl_rl 扩展路线、直接对齐 upstream noise/DR、本地 TensorBoard、自行选择除 GPU3/GPU5 外的空闲 GPU。Phase0 目标是在训练前确认原版 boxing npz 的 joint/body ordering、坐标系、quaternion/velocity 语义，避免后续 reward/reset 全部建立在错误索引上。

**Initial evidence:**

- 原版 npz：`/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226`
- 86 files = 43 original + 43 mirror，`fps=50`，总时长约 1766s。
- npz 不存 joint/body names；`csv_to_npz.py` 直接 dump Isaac `robot.data.joint_pos` 和 `robot.data.body_pos_w`，因此输出顺序是 Isaac/PhysX articulation 顺序，不是输入 csv joint list 顺序。
- MJLab G1 joint order 已用 `mjlab_skill` env 查询，为左右腿各 6、waist 3、左右臂各 7 的 MJCF tree order；body order也是 `pelvis -> left leg -> right leg -> waist -> left arm -> right arm`。
- 抽查 `kangning-001.npz` 的 body z 分布显示低位脚部 body 不在 MJCF ankle indices，说明 body ordering 很可能不同，必须提取 Isaac ordering。

**Next step:** 使用 Isaac Lab 环境实例化 upstream `G1_CYLINDER_CFG`，导出真实 `joint_names/body_names`，并与 MJLab names 对齐生成显式 mapping。
