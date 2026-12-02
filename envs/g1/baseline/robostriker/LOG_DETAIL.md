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

## [2026-12-03 00:36] Isaac/PhysX ordering 提取成功

**Why:** npz 是 upstream `csv_to_npz.py` 直接 dump 的 Isaac `robot.data` 数组，必须知道 Isaac/PhysX 的真实 joint/body order，才能映射到 MJLab/MJCF order。

**Command:**

```bash
OMNI_KIT_ACCEPT_EULA=YES \
ROS_PACKAGE_PATH=/data1/dev/robostriker/data/assets_gdrive/assets \
CUDA_VISIBLE_DEVICES=6 \
/data1/dev/robostriker/envs/isaaclab-py310/bin/python \
  envs/g1/baseline/robostriker/scripts/extract_isaac_ordering.py \
  --headless \
  --output envs/g1/baseline/robostriker/artifacts/phase0/isaac_g1_ordering.json
```

**Result:**

- 输出：`artifacts/phase0/isaac_g1_ordering.json`
- Isaac/PhysX order 与 MJLab/MJCF order **不同**。例如 Isaac joint order 前几个是：
  `left_hip_pitch, right_hip_pitch, waist_yaw, left_hip_roll, right_hip_roll, ...`
- MJLab/MJCF order 是：
  左腿 6 个、右腿 6 个、waist 3 个、左臂 7 个、右臂 7 个。
- body order 也同样不同；脚部低位 body 在 npz/Isaac indices 14/15/18/19 附近，和 MJCF ankle indices 5/6/11/12 不一致。
- Isaac 进程写完 JSON 后在 shutdown 阶段高 CPU 卡住；结果是完整的，手动结束了该提取进程。不影响 GPU3/GPU5 原样复现任务。

**Next step:** 用该 mapping 将 npz frame 写入 MJLab G1，验证 body pose/velocity 是否一致。

## [2026-12-03 00:49] MJLab FK/mapping 验证通过

**Why:** ordering 不能只靠名字推断，必须实际把 npz 的 root+joint state 写入 MJLab G1，并比较 forward kinematics。

**Command:**

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=6 .venv/bin/python \
  baseline/robostriker/scripts/validate_motion_mapping.py \
  --mapping-json baseline/robostriker/artifacts/phase0/isaac_g1_ordering.json \
  --output baseline/robostriker/artifacts/phase0/mapping_validation.json
```

**Result:**

`kangning-001.npz` 多个采样帧结果：

- body link position error: max `< 1e-6 m`
- body link quaternion error: max `0.056 deg`、mean `0.001 deg`
- body angular velocity error: max `< 2.1e-5 rad/s`
- npz `body_lin_vel_w` 与 MJLab **COM linear velocity** 对齐：max `0.036 m/s`、mean `0.0087 m/s`
- npz `body_lin_vel_w` 若错误地与 MJLab link-origin velocity 比较，max error `0.619 m/s`

**Conclusion:**

1. joint/body reorder mapping 正确。
2. npz position/quaternion 是 **link frame**。
3. npz linear/angular velocity 是 **center-of-mass frame velocity**（angular velocity 与 link/COM 不区分时数值一致）。
4. 后续 tracking reward 中 velocity target 应对齐 MJLab `body_com_lin_vel_w`，不能误用 `body_link_lin_vel_w`。
5. quaternion 均为 wxyz，无需额外坐标系旋转；不需要 Y-up/Z-up 转换。

**Next step:** 实现 MJLab 侧 RoboStriker multi-motion loader/command，并按 upstream Stage1 的当前帧+4个未来帧 command contract 输出训练观测。
