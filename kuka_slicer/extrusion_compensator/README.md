# 挤出量补偿器

`extrusion_compensator` 是独立的路径后处理包：它配对读取同一任务的平面
NPZ 与曲面映射后的 NPZ，并直接替换已有的 `layer_XXXX_R_E` / `layer_XXXX_F_E`
累计 E 数组。

- 提供解析曲面 `target` 时（`local_layer_thickness_v1`，主 UI 与曲面映射服务默认模式）：
  - 树脂 `R` 正挤出段按相邻映射逻辑层的局部竖向层厚比缩放（在保持 XY 不变的高度场映射下，`dA_surface * dn = (dA_xy / cosθ) * (dh_z * cosθ) = dA_xy * dh_z`，严格守恒三维体积），并限制在 `[min_thickness_ratio, max_thickness_ratio]`（默认 `[0.2, 2.5]`）：
    `ΔE_curve = ΔE_flat × clip((h_flat + (α_l − α_prev) · H(x_mid, y_mid)) / h_flat, min_ratio, max_ratio)`
  - 连续纤维 `F` 不可拉伸，仍按三维段弧长比缩放：`ΔE_curve = ΔE_flat × (曲面三维段长 / 平面三维段长)`。
  - 同时写入 `core_processing.source_e_profile_mode = "piecewise_preserve_v1"`，确保 Core B 样条拟合保留逐段变化的 `dE/ds`。
- 未提供 `target` 时（`arc_length_ratio_v1`，向后兼容两参数调用）：对每个正挤出段使用 `ΔE_curve = ΔE_flat × (曲面三维段长 / 平面三维段长)`。

路径键、数组形状、NaN 填充、XY、逻辑层号、路径与点的顺序均保持不变；没有
`_E` 的材料也不会被虚构出 E。零或负的 E 增量（例如零挤出贴边连接段与回抽语义）原样保留。
