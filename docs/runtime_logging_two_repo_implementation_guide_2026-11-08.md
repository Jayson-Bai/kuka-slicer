# 上位机与 ESP 固件：白名单运行日志、旁路写盘与 1Hz UI 更新实施指导

> 编写日期：2026-11-08（Asia/Shanghai）。
> 本文件是交给后续 agent 的实施说明，不代表功能已经实现。
> 本轮仅新增本指导文件，没有修改两个目标仓库的实现代码、配置、固件或历史日志。
> 执行前先阅读第 1、2、3、17 节；不要跳过现有行为基线而直接改定时器。

## 1. 目标、优先级与不可改变的边界

### 1.1 用户最终要求

1. 正式运行日志只连续保存第 3 节规定的六类业务数据。
2. 其他回传数据继续服务 rqt，但数值、文本、图形显示每秒更新一次，不进入正式运行日志。
3. 活跃挤出期 ESTAT 热数据每 200–250ms 一个真实新样本；空闲期至少维持约 1Hz。
4. ESTAT 冷数据和 USTAT 全程约 1Hz；latency 固定 300ms 快照。
5. EV/EVACK/EVDONE 按事件记录；host 每个实际 E 包均记录，不进行时间降采样。
6. 日志写盘不得成为 RSI 回复、E 发送、事件屏障或 MCU 运动规划的等待条件。
7. 记录完整性能够被验证；不能用重复旧样本、插值或补零制造达标频率。

### 1.2 本项目的保证范围

优先级：原有控制语义与通信时序 > 日志完整性 > UI 显示与日志导出。

在验收负载及规定的磁盘停顿范围内，要求日志无静默丢失。超出有限缓冲能力时，通信继续按原有控制规则运行；日志状态变为 incomplete/degraded，并给出可识别的缺口。不能宣称“任意磁盘故障下永不丢失且永不阻塞”。

“不影响实时链路”应落实为：关键路径不增加无界等待；测量新增路径开销；在同负载 A/B 测试中满足第 16 节的约定门槛。没有硬件 A/B 数据时只能报告软件验证通过，不能宣布实时性验收完成。

### 1.3 禁止顺手改动

- 不修改 RSI 运动插补、序号推进、暂停/恢复/ABORT、CUT 屏障的业务语义。
- 不修改 E 的 canonical_v1 格式、精度、去重、extrude_scale 应用位置或 prepare/write/commit 成功条件。
- 不修改 MCU 2ms 规划周期、前馈估计、限速、加减速、RMT 提交与完成计数的算法。
- 不因为日志异常自动发 ABORT、RESET、清除故障或补发 E。
- 不把 EVACK/EVDONE、ready 状态处理或 UI 中的控制流程降成每秒执行。
- 不把日志健康诊断扩展成保存完整 RSI XML、所有 UART 原文、全量轨迹和 UI 快照的理由。
- 不安装新的后台全量记录服务来掩盖现有日志发布仍位于通信路径的问题。
- 本文的执行交接不等于对真实设备的烧录、运动、加热或故障注入授权；这些步骤执行前确认当时已有授权及现场条件。

## 2. 仓库、证据基线与执行前检查

### 2.1 两个实际修改目标

| 目标 | 容器 | 容器内仓库 | Windows 文件访问 |
|---|---|---|---|
| 上位机 | `kuka_drivers_mounted` | `/home/jayson/kuka_ram_ws` | `\\wsl.localhost\Ubuntu2204_ros2\home\jayson\kuka_ram_ws` |
| ESP 固件 | `esp-idf-dev` | `/home/jaysonbai/esp/IDF_Test` | 本次未确认可靠的宿主机映射；通过容器中的真实目录操作 |

本指导文件存放在 `F:\CodeX_ws\kuka_slicer\docs` 仅为交接方便。
**禁止在 `kuka_slicer/packages/offline_path_planner` 或其他复制目录代替修改实际上位机。** 不自动同步两个仓库的改动到切片器。

复核时的提交：

- 上位机：`c8737d36f1dc131bb2967f0610abfbfbab5c2ea9`。
- 固件：`45e3df8395bbcd63ab9d8dfc22aa0fe981ea511c`。
- 上位机存在未跟踪 `data/diagnostic_logs/`；固件工作树干净。

这些是文档编写基线，执行时重新核对，不要覆盖用户后来改动。代码路径和函数名优先于本文的参考行号。

### 2.2 已证实的架构问题

| 位置 | 事实 | 修改含义 |
|---|---|---|
| 固件 `serial_reader.c::status_task()` | STAT、完整 ESTAT、USTAT 共用 1000ms 循环 | 必须拆分采样/调度，不是 host 单独加快写日志 |
| 固件 `uart0_write()` | 外层 TX mutex 无限等待，内部 UART 驱动也可能等待缓冲 | 遥测发送不能继续与控制分发形成同步等待链 |
| host `UartNode::handle_line()` | 先发布 raw，再处理 STAT/EVACK/EVDONE | 日志发布可能延迟关键响应处理 |
| host `UartNode::write_line()` | 在真正写串口前发布 TX 日志 | 现有 TX 日志不是写入成功证明 |
| rqt `_spin_once()` | 50ms 定时器每次执行一个 ROS 回调 | 不能作为高频完整采集入口 |
| `DiagnosticLog` | UI 线程编码/压缩，手动导出才落盘 | 进程退出与 UI 负载影响日志保障 |
| latency 节点 | 默认 200ms，EACK 到达还额外发布 | 必须明确改为 300ms 定时快照，不混入事件触发快照 |
| latency `last_extrude_abs` | 来自 EACK，可能随后被旧 STAT 覆盖 | 不能充当每包 host E 日志来源 |
| rqt 状态/位置回调 | 同时执行显示及到位、换头等流程 | 必须拆开逻辑与渲染，不能整体降频 |

### 2.3 已存在的环境与测试陷阱

- 容器曾同时运行多个 `uart_log_sink` 和 socat 伪串口进程。不要未经确认终止用户进程。
- `install/uart_bridge/lib/uart_bridge/uart_log_sink` 有残留二进制，但当前源码和 CMake 没有对应目标。不能把该残留当作本次实现，也不能依赖其行为。
- 固件旧 build 元数据曾显示不同提交，不能推断当前源码已烧录到板上。
- 旧 JSONL 有两个空文件、三个非空文件；三个非空文件各有一条不完整尾行。
- 两个大测试文件完整消息载荷及顺序相同，不是独立实验；其中 ESTAT 主要业务字段恒定，仅附加 SEQ 改变。这批日志不能证明硬件 20Hz 新采样。
- 既有相关源码契约检查曾为 19 通过、1 失败；失败项 `test_extrude_reset_can_complete_from_stat_clear_without_ack_done` 仍要求 STAT 清零，而当前代码用 EVDONE 完成 reset。
- `system_manager_node::publish_ui_status()` 内含心跳失效和系统状态推导。不得未经拆分把其周期直接改到 1000ms。

### 2.4 执行纪律

1. 读取两个仓库适用的 AGENTS.md/RTK.md，核对容器和目录，分别记录 git status。
2. 优先小范围 `rg` 和函数阅读；可继续用 context-optimization 技能维护边界摘要。
3. 如使用 Graphify，应按仓库规则更新索引并限制查询范围；它不能替代源码，也不是本方案实施的强制依赖。
4. 用户要求：执行失败导致需要改变方式/逻辑时，告知原因并请求审批；不要失败后静默换工具链、仓库或测试语义。
5. 本说明包含可执行方案，但不要求多 agent。若使用多 agent，遵守当时明确的委派授权；不要让不同 agent 同时编辑同一接口。

## 3. 正式日志合同：业务字段白名单

### 3.1 六类业务记录

| `kind` | `data` 允许的字段 | 采集规则 |
|---|---|---|
| `estat_hot` | `state,target_steps,submitted_steps,last_seq,ff_sps,v_sps,fault` | 活跃 200ms；空闲 1000ms；每次对应真实 MCU 快照 |
| `estat_cold` | `completed_steps,phase,hard_fault` | 1000ms；与所属 full 帧关联 |
| `ustat` | `fifo_ovf,buffer_full,line_drop,seq_gap,parse_err` | 全程 1000ms，包括无 E 时段 |
| `latency` | `seq_lag,ack_delay_ms,linux_mcu_delay_ms,mcu_robot_delay_ms,robot_match_error_mm` | host 每 300ms 一次 |
| `event` | `event_type,event_stage` | stage 为 EV/EVACK/EVDONE；事件身份及时间见信封 |
| `e_tx` | `last_extrude_abs` | 每个实际尝试写入的 E 包一条结果记录；不按 300ms 降采样 |

对于 `e_tx`，写失败的记录仍可保存相同业务字段，但信封 `tx_ok=false`，不可计入已发送成功数量。抑制重复值或拒绝非法值且未尝试发送的情况不制造 `e_tx`。

EVERR 的原有控制处理不在本次擅自修改。它用于 UI 和事件异常/会话不完整标记，不伪造 EVDONE；第一版不增加常规 EVERR 原文业务流。如后续用户要求保存 EVERR 业务内容，单独扩展版本化合同。

### 3.2 允许的最小信封信息

业务字段之外仅允许保证关联、时间与有效性所必需的信息，不使用“元数据”名义保存全量遥测。

| 字段 | 含义与约束 |
|---|---|
| `schema_version` | 第一版为 1；解析器严格检查 |
| `run_id` | host 会话 UUID；同会话所有生产者一致 |
| `producer_id,producer_epoch,record_seq` | 来源、来源进程实例、该实例连续记录编号；用于查缺口/重连 |
| `kind` | 上述六类之一 |
| `host_mono_ns` | 在源端捕获的 host CLOCK_MONOTONIC 时间；不是写盘时间 |
| `host_wall_ns` | 可选；或以 manifest 的 wall/mono 锚点换算。不得用于间隔统计 |
| `mcu_boot_id,mcu_sample_seq,mcu_sample_us` | MCU 周期遥测身份/时间；无该信息时为 null，不能填 host 接收时间冒充 |
| `mcu_event_us` | 仅MCU事件回执，保存原EVACK/EVDONE中的发生时间；不能误写入周期sample时间字段 |
| `tool_id,trajectory_seq,event_request_id,reset_epoch` | 按记录适用；不适用时 null |
| `valid,invalid_reason,source_age_ms` | 无效、缺字段、陈旧值等质量标记；latency 可按字段分别有效 |
| `tx_ok,bytes_written` | 仅 host TX 类，说明 OS 写入结果；不代表 MCU 已执行 |

collector 接收时间、写入时间、高水位等可用于内存健康统计和测试侧报告；没有分析需求时不必每条写入信封。

完整 ESTAT 同时含热、冷字段时生成两个业务记录，它们共享同一 MCU 快照身份，分别具有连续 host `record_seq`。不能在 full 帧同一采样点额外重复生成另一个 hot 样本。

区分内部 `capture_seq` 与正式 `record_seq`：前者覆盖所有被捕获的UART消息，后者仅在生成白名单记录时分配。非白名单消息不落盘不会造成record_seq假缺口；捕获阶段溢出则通过capture计数/缺口进入integrity，不能因尚未生成record_seq而被掩盖。一个full捕获对应两条业务记录，计数对账必须考虑这一映射，不能简单要求各级条数相等。

host与MCU的reset计数不得假定天然相同。host可在已确认的reset事件完成后推进自己的逻辑区间，但必须通过事件请求ID和随后MCU快照建立映射；第一帧boot身份未知、连接恢复或reset结果不明时使用null/未绑定，不凭猜测套用旧boot/epoch。schema实现时可把信封reset_epoch拆为明确的host_reset_epoch和mcu_reset_epoch，保持其属于关联信息。

### 3.3 会话级文件

正式目录可以包含：

```text
run_<UUID>/
  manifest.json
  records_000001.jsonl.partial
  records_000000.jsonl
  integrity.json
```

- manifest：代码/构建版本、schema、配置周期、工具换算参数、会话时钟锚点、开始/结束原因、测试或真实运行标识。
- integrity：各生产者起止编号、产生/接收/写入计数、溢出/解析错误总数、缺口范围、未完成尾行、会话是否完整。只保存日志自身完整性结果，不保存其余业务遥测历史。
- 不在正式业务日志增加 `ui_status`、`current_correction`、`sent_xml`、全量 `uart_raw`、温度、风扇、轨迹表。
- 用户未要求的 `cmd_drop`、`old_seq`、RMT 诊断、qdepth 等继续显示在 1Hz UI 缓存中。虽然有诊断价值，第一版也不能自行加入业务日志白名单。

### 3.4 数据类型与语义

- 步数为有符号 64 位整数；JSON 不得先转 float。离线检查器建议 Python 整数；JS 消费时显式处理超过 2^53 的精度。
- E 采用线上 canonical 十进制值，保留六位小数的精确表示。推荐 `last_extrude_abs` 为十进制字符串（单位 mm），分析时用 Decimal；schema 明确类型，不在同一版本混用字符串与 float。
- MCU 的 `host_total_um` 实际单位为 10^-6 mm，不是通常意义的微米；该字段不加入正式业务日志，但参与内部解析/对照时必须使用正确单位。
- `fault`/`hard_fault` 用统一 uint32 或固定十六进制字符串，schema 选定后全链一致。
- 非有限浮点数输出 JSON null，并标 invalid；不输出非标准 JSON 的 NaN/Infinity。
- `phase` 是步进积分小数余量，不是打印工艺阶段。
- `completed_steps` 是 RMT 脉冲完成账本，不是编码器反馈的真实材料位移。
- `target_steps-submitted_steps` 是规划残差；本次不新增追赶项字段，也不声称 `v_sps-ff_sps` 等于内部追赶控制量。

## 4. 推荐 host 架构与线程边界

### 4.1 第一版选型

使用 C++17 实现有界采集组件和独立记录节点。推荐包名：

- 新增 `src/my_project/runtime_logging_core`：无 ROS 依赖的采集队列、IPC 客户端、序列化/校验组件。
- 新增 `src/my_project/runtime_logger`：ROS 2 管理节点、Unix socket 接收、后台写盘、健康状态与导出接口。

同一 Linux 容器内的正式日志通道选择 **AF_UNIX/SOCK_SEQPACKET**，与 ROS UI/监控发布通道分离。它只在后台 relay 线程使用，不在 UART/RSI 关键线程调用。选择该方案是为了明确本地消息边界、反压与连接生命周期，不依赖 DDS 的可靠性语义来宣称日志完整。

不同时实现共享内存、UDP、rosbag、DDS-only 等多套可切换权威日志通道。若执行者希望换方案，先说明维护成本、背压语义、丢失可检测性及原因，遵守用户的执行方式变更规则。

```mermaid
flowchart LR
    RX[UART RX: 控制处理与捕获] --> QRX[预分配 RX ring]
    TX[UART TX: 原有写入与捕获] --> QTX[预分配 TX ring]
    QRX --> RELAY[后台解析/分流]
    QTX --> RELAY
    RELAY --> LOG[日志待发队列]
    LOG --> IPC[独立 IPC relay]
    IPC --> COL[独立 runtime_logger 进程]
    COL --> DISK[有界写盘队列与 writer]
    RELAY --> OBS[独立 ROS 观测发布队列]
    OBS --> LAT[latency 节点]
    LAT --> LQ[latency 日志 ring/relay]
    LQ --> COL
    RELAY --> CACHE[最新 UI 缓存]
    CACHE --> UI[每秒 UI 快照]
```

### 4.2 关键路径允许与禁止的工作

允许：读单调时钟、复制固定长度小结构、非阻塞尝试入队、更新来源编号及计数。

新增日志路径禁止：文件 I/O、JSON/gzip、socket send/connect、等待队列空间、等待消费者、在关键锁内 ROS publish、无界重试、每包打印警告。

这不等于删除现有 E 命令序列化或 boost::asio::write。它们是当前控制路径的一部分，保持行为；本次只禁止新增日志工作延伸其阻塞。

### 4.3 队列所有权

- RX ring：唯一生产者为 UART read_thread，单消费者为后台分流线程。
- TX ring：由已有 `serial_write_mutex_` 串行化的发送调用者生产。明确只有持有该锁时才允许生产，验证所选 ring 支持“不同线程、外部串行化的生产者”；不满足则采用有界 MPSC，不能误用无保护 SPSC。
- latency ring：单 executor/timer 生产；若使用多线程 executor，指定互斥 callback group 或使用合适队列。
- 每个 ring 为固定容量；满时立即返回 false，编号仍推进，drop 计数增加。
- 事件预留容量与 E 高频记录隔离。可以为 RX 事件、TX 事件设置专用小 ring，但必须保留全局 capture 编号与每 lane 顺序，以便重建；跨 lane 不假定出队顺序即发生顺序。
- UI 缓存允许覆盖旧值；正式日志队列正常负载下不允许“只保留最新值”。

容量建议：正式有界缓冲总有效数据初始 8MiB，事件预留至少 256 条；将生产者 ring、IPC 待发、writer 队列各自容量算清，不能每一级无意再复制 8MiB，也不能把内核 socket buffer 当作唯一保障。

需要在文档里给出分配表、结构体 sizeof、有效条数和峰值保留时长；8MiB/50KiB/s≈164 秒仅为总有效字节的理想估算，不是任意一级 ring 都能撑 164 秒。

## 5. 新增 runtime_logging_core：文件和函数合同

建议文件结构：

```text
runtime_logging_core/
  CMakeLists.txt
  package.xml
  include/runtime_logging_core/capture_record.hpp
  include/runtime_logging_core/bounded_ring.hpp
  include/runtime_logging_core/producer.hpp
  include/runtime_logging_core/ipc_protocol.hpp
  include/runtime_logging_core/whitelist.hpp
  src/producer.cpp
  src/ipc_client.cpp
  src/whitelist.cpp
  test/...
```

| 类/函数（建议名） | 必须实现的职责 | 验证重点 |
|---|---|---|
| `CaptureRecord` | 固定容量载荷、source stamp、capture ID、direction/type、TX result | 无每条堆分配；超长不可静默截断成合法帧 |
| `Producer::try_capture()` | 有界、非阻塞捕获；无文件/socket/ROS 操作 | 满队列、consumer 停止、并发正确性 |
| `Producer::snapshot_health()` | 读取产生数、入队数、drop、最后序号 | 不能通过已满数据队列才能报告丢失 |
| `Relay::drain()` | 转移拥有权、解析、构造白名单记录、分流 UI/观测 | IPC/DDS 任一阻塞不能卡住另一路及生产者 |
| `WhitelistEncoder::encode()` | 严格 kind→data key 白名单、JSON 合法性 | 未允许 key 不落盘；NaN/整数/E精度 |
| `IpcClient::try_send()` | 非阻塞 SOCK_SEQPACKET；EAGAIN 保留待发消息 | 成功前不丢弃；ENOTCONN/重连/EMSGSIZE |
| `IpcClient::connect_or_retry()` | 仅后台带退避重连，无忙循环 | logger 不存在时控制不变、内存有界 |
| `Producer::close()` | 生产停止后 drain/end marker；有限关闭时间 | 不在未停止生产时销毁 ring |

IPC 载荷建议使用版本化显式字段编码，或后台生成的紧凑 JSON/CBOR 单条消息。禁止裸发送带指针、std::string 或 ABI padding 的 C++ struct。最大单条消息长度明确限定，例如 4096B；超过上限产生 schema/size 错误，不截断后继续。

握手必须带 protocol_version/run_id/producer_id/producer_epoch。socket 文件设定合理权限；通过会话路径和 peer 身份防止另一测试实例串入正式日志。

### 5.1 反压与掉线规则

1. writer 变慢 → collector 写盘队列满 → collector 暂停读取该数据连接 → socket buffer 满 → relay 的 send 返回 EAGAIN → relay 保留消息 → producer ring 最终可能满。
2. 不用任何阻塞回调将上述反压传回 UART/RSI。
3. collector 对一个已经接收的包须有保留槽，不能“先 recv 再发现没容量然后丢弃”。
4. send 成功只代表交给本地内核，不等于文件持久化；manifest 必须区分 captured/received/written/durable。
5. 第一版不承诺 recorder 进程崩溃后的无损重放。重连建立新记录 epoch/分段，旧段标 incomplete；禁止自动接回并宣称同一段完整。
6. 正常断开要有 END/最后序号与 collector 结束确认；只允许后台关闭流程等待，不能在运行期通信线程等待 ACK。
7. 有界队列溢出的健康摘要通过独立小控制通道或重连握手恢复报告，不能依赖已溢出的同一队列才能写出错误。

## 6. 上位机 uart_bridge：逐函数修改

文件：`src/my_project/uart_bridge/src/uart_node.cpp`。

### 6.1 `UartNode()` 与析构函数

- 增加日志启用、run_id、socket 路径、有界队列容量、UI 快照周期等启动参数。
- 创建 ring、生产者健康状态、分流/IPC/ROS 观测发布工作线程。
- 日志组件初始化失败必须对外显示 recording unavailable；原有 UART 初始化/控制行为不因此改变。不得把日志 unavailable 伪装为可采集实验。
- `open_serial()` 成功及工作线程准备好后开始 RX。记录器先启动可以改善覆盖，但不能把 logger 可用作为机器人 ready 的新增条件。
- 析构顺序：停止/关闭原有串口接收与发送入口 → join 原有线程 → 关闭日志生产者 → 限时 drain/END → join 日志线程。禁止悬空访问、detach 后进程提前退出。

### 6.2 `read_loop()`

- 保留现有串口 read_some、按换行组帧逻辑。
- 形成完整行时捕获 `host_rx_mono_ns`，在进入 JSON、DDS 和磁盘前完成。
- 捕获时间表示“host 读线程观察到完整行”，不是 USB 电线上最后一位到达的硬件时间。
- 遥测帧最大长度应与固件新格式一起验证。现有 256B read buffer 只是 read_some 分块长度，不是整行长度，不应误判为只能接收 256B。
- 为 `recv_buf_` 设置合理上限与丢弃到下一换行的恢复策略；不得将过长消息截成看似合法事件。
- 如果这项边界修复改变已有异常路径，要用伪串口测试证明不影响正常组帧。

### 6.3 `handle_line()`

建议改为接受显式来源时间：`handle_line(line, host_rx_mono_ns, capture_id)`。

- 保留 STAT、EVACK、EVDONE 的原有控制路由、调用顺序及事件完成条件。
- 移除同步 `publish_uart_log("RX", line)` 对控制处理的前置依赖。
- 以固定长度复制/非阻塞入队捕获整行，复杂解析放到后台；接收时间不因稍后处理而改变。
- `ESTAT` 必须以完整 token 匹配，不能用能误匹配 `ESTAT_H` 的前缀解析。
- 过长、非法、未知遥测消息不参与控制；保存日志质量错误摘要并供 UI 显示，默认不将全部坏帧原文落盘。

### 6.4 `write_line()`

保留 `boost::asio::write()` 返回值与 `on_heartbeat()` 中 commit 的对应关系。

建议加入仅在内存中的 `TxContext` 参数，或明确重载，传入 kind、tool、trajectory_seq、event_request_id、格式化后的 E。不要在串口锁内重新用字符串流解析 E。

逻辑顺序：

```text
获得现有 serial_write_mutex
分配 TX 尝试编号、读取写入开始时间
执行原有完整 write
读取结束时间，取得 written/error
向预分配 ring 尝试写入一条 TX 结果记录
释放串口锁
按原有语义返回成功或失败
```

- 一条 E 只记录一条带结果的 e_tx，避免尝试/成功各记一次造成双倍计数。
- `host_mono_ns` 定义为写入开始；结束时间可作为 TX 元信息保留或用于健康统计，schema 固定。
- 短写/失败仍有结果记录；不会因此改变原有 E 重试或 commit 行为。
- 即使日志 ring 满，write_line 的返回值仍取决于串口写入结果，不得用日志结果替代。
- 旧 `/uart/raw` 的 TX 行可以在后台保持兼容，但不能被正式记录器当作成功证明。

### 6.5 `on_heartbeat()` 与 `extrusion_wire.cpp`

- 保留 paused/aborted/has_pending_event guard。
- 保留 dispatch_policy、scaled、prepare、只有完整 write 成功才 commit 的顺序。
- 使用 candidate 中的 canonical 值构造 e_tx；如需要扩展 candidate 元信息，只增加观测字段，不改变 rounding/精度。
- 不在此增加 300ms 节流。250Hz 是日志设计上限场景，不是要求强制增加 E 发送频率。
- 测试 initial zero、重复 E、负 E、工具切换、reset、legacy 模式时，原有发送决策必须不变。

### 6.6 `on_triggered_event()`、`handle_event_response()`、`check_event_completion()`

- 发出 EV 时记录 wire_request_id 与事件类型；trajectory trigger_seq 和 wire ID 不能混用。
- 接收 EVACK/EVDONE 时记录实际响应 ID、阶段及 MCU 时间，不以后续 UI ready 时间替代。
- CUT 的非阻塞、extrude_sync 对 cut_done 的依赖、extrude_reset 的 EVDONE 完成条件保持不变。
- 重复 ACK/DONE 原样计入事件观测，但根据 event ID/stage 标明重复；不能让重复日志使控制状态重复完成。
- 日志线程不能读写 current_event_ 或 ready 状态；只处理已经复制的观测信息。

### 6.7 `publish_uart_log()` 与新后台分流函数

建议新增 `process_observation()` / `publish_observation_loop()` / `publish_ui_snapshot()`。

- `publish_uart_log()` 改为仅后台执行的兼容接口，或改名以防被控制线程再次调用。
- `/uart/raw` 若保留，明确为可选诊断兼容 topic，正式 logger 与新 UI 均不依赖它。
- latency 改订阅带 source timestamp 的新 topic，见第 7 节。
- 记录器只收到六类白名单业务记录；非白名单数据只更新 UI cache。
- DDS 发布使用独立队列/线程；即使 reliable publish 等待，也不能阻塞 IPC 日志通道或 UART 控制线程。该观测队列满须影响 latency 有效性，而不是静默当作正常。

### 6.8 构建改动

`uart_bridge/CMakeLists.txt`、`package.xml` 增加 runtime_logging_core 依赖和新消息依赖，注册真实测试。不能复活无源码的旧 uart_log_sink 安装残留当作新实现。

## 7. ROS 接口与 latency 节点

### 7.1 新增内部观测消息

在 `my_project_interfaces/msg` 中新增建议名 `UartObservation.msg`：

```text
uint64 host_mono_ns
builtin_interfaces/Time host_ros_stamp
uint64 capture_seq
string producer_epoch
uint8 direction
string line
bool tx_ok
```

这是内存/ROS 内部消息，不等于日志字段白名单。允许原文在进程间传递以供解析，但正式文件仅保存允许字段。消息字段可按真实需求精简；保留来源时间和有序身份是硬要求。

新增 UI 聚合消息 `RuntimeTelemetryUi.msg`，包含最新温度/风扇/完整 ESTAT、USTAT、latency 显示数据及各自 age/valid；可以复用已有类型，避免用一大段 JSON string 替代所有类型检查。该 topic 每 1000ms 发布一次，覆盖旧缓存。

新增 `RuntimeLogHealth.msg` 供 UI 每秒显示：recording 状态、run_id、最后持久化时间、drop/parse/write 错误摘要、输出目录。它是日志健康信息，不是高频业务流。

在 `my_project_interfaces/CMakeLists.txt` 注册新 msg/srv；只有实际需要导出服务时添加 `FinalizeLogSegment.srv`，不要为完整性统计增加不必要 RPC。

### 7.1.1 明确 topic、发布者及UI聚合归属

在 `runtime_logger` 包中新增独立可执行文件 `runtime_telemetry_ui_node`，它与writer进程分开，文件系统故障不影响其缓存更新。该节点没有控制命令发布权限，也不读取实时串口。

| Topic | 发布者 → 订阅者 | 周期/用途 |
|---|---|---|
| `/uart/observation` | uart_node后台观测线程 → latency节点 | 保留所需源时间和消息；非UI高频输入 |
| `/uart/telemetry_ui` | uart_node后台UI缓存线程 → UI聚合节点 | 1Hz；最新STAT/完整ESTAT/USTAT及age/valid |
| `/extruder/latency_status` | latency节点 → UI聚合节点 | 300ms；正式日志通过独立producer/IPC输出，不依赖订阅此topic写盘 |
| `/runtime/telemetry_ui` | UI聚合节点 → rqt | 1Hz；最新UART显示值与latency显示值 |
| `/runtime/log_health` | runtime_logger → rqt | 1Hz；日志完整性与写盘状态 |
| `/uart/raw` | uart_node后台兼容线程 → 显式旧诊断订阅者 | 默认关闭或明确兼容模式；不作为正式采集来源 |
| `/printhead/status` | 原uart_node → 原控制消费者 | 原周期/事件语义不变，不能按UI需要节流 |
| `/ui/status` | 原system_manager → 原控制/界面逻辑消费者 | 原推导节奏保留，只有渲染1Hz |

对应新增 `UartTelemetryUi.msg`（建议名），由 `RuntimeTelemetryUi.msg` 包含该类型及现有latency类型，避免两处重复定义同一套字段。

UI聚合函数建议：`on_uart_ui()`、`on_latency_status()`、`make_ui_snapshot(now)`、`publish_ui_snapshot()`；回调只更新latest缓存，timer每秒复制并发布。缓存到期显示stale，不在断流后继续显示为当前值。

UI topic采用KeepLast(1)及可兼容的best-effort配置；控制topic保持既有QoS。观测topic可使用有界reliable队列，但其publish只允许发生于独立后台线程，必须能检测内部drop并使相关latency失效。DDS可靠性不能替代正式IPC日志的计数对账。

### 7.2 `extruder_latency_monitor_node.cpp` 修改点

| 函数/结构 | 修改 |
|---|---|
| 构造函数 | 默认周期从 200 改为 300；订阅 UartObservation；接入日志 producer；UI 输出由 1Hz 聚合处理 |
| `AckInfo` | 增加 host RX mono、匹配 heartbeat 时刻、有效性/工具/reset epoch；保留 MCU 时间 |
| `StatInfo` | 明确 `last_e_seq=-1` 无效，不转成 uint32 最大值；字段解析必须完整才能 valid |
| `on_uart_raw()` | 替换为带来源时间的 `on_uart_observation()`；旧 raw 只作为显式兼容模式，不能重复订阅双算 |
| `handle_eack()` | 使用源端 host 时间计算，不用 callback 到达 now 作为接收时间；更新缓存/统计后不额外 publish 快照 |
| `handle_stat()` | 从干净对象解析，失败不得继承上一帧字段并标新鲜；保存 MCU last_e_us 与 host 来源时间 |
| `on_heartbeat()` | 保留原序号关联；重复 seq 的 timestamp 不能无意覆盖第一次相关发送依据；定义匹配策略并测试 |
| `make_status_locked()` | 从明确的有效来源产生各项指标；输出每项 valid/age，不混用旧 STAT 覆盖新 ACK |
| `publish_status()` | 单一 300ms timer 触发；锁内复制快照，锁外入日志 ring/发布；仅写白名单五个业务字段 |

### 7.3 必须修正的指标口径

- `ack_delay_ms` 是 host 心跳关联时刻到 host 看到 EACK 的间隔，不是纯 UART 单向传输耗时。若使用 ROS stamp 相减，确保两个时刻属于同一 ROS clock；保留 host mono 用于源端间隔，检测时钟跳变。
- `linux_mcu_delay_ms`、`mcu_robot_delay_ms` 原本是序号差乘 RSI 周期的估计。第一版保留这一口径但在 manifest 写明定义，不能悄悄改算法后沿用旧结果解释。
- ACK 已很旧、heartbeat 停止、机器人匹配失效、MCU reboot/reset 后，相关值必须 null/invalid，不沿用旧数值冒充当前状态。
- `seq_lag` 来源需要明确：使用可比较且最新的有效 MCU 接受序号，而不是永远优先旧 STAT。来源比较不能仅比较整数大小，应结合 boot/reset epoch、MCU 时间、host 到达时间以及 uint32 回绕。
- 初始建议 age 门槛：ACK 1000ms、STAT 1500ms、机器人状态 500ms；这些是可配置初值，需根据真实 E 稀疏/空闲工况验证。无挤出时依旧生成 latency 记录，但缺乏新观测的字段为 invalid，不能解释成零延迟。
- host mono 和 MCU mono 不直接相减。第一版保留各自时钟域与事件关联，不额外承诺硬件时钟同步。
- 不再使用 latency 中的 last_extrude_abs 生成 e_tx。该旧字段可为 UI 兼容暂留，但正式写盘从 uart_node 发送处采集。

## 8. 独立 runtime_logger 节点：写盘与生命周期

建议目录：

```text
runtime_logger/
  CMakeLists.txt
  package.xml
  src/runtime_logger_node.cpp
  src/collector.cpp
  src/jsonl_writer.cpp
  src/session_manifest.cpp
  include/runtime_logger/...
  scripts/check_runtime_log.py
  test/...
```

### 8.1 函数职责

| 函数（建议名） | 行为 |
|---|---|
| `start_session()` | 生成/验证 run_id，创建唯一目录、锁、manifest 和 IPC socket；标状态 recording |
| `accept_producer()` | 协议版本、run_id、producer_epoch 校验；登记来源及初始计数 |
| `receive_record()` | 长度/schema/白名单校验、序号连续性检查；有界入 writer 队列；不执行磁盘写入 |
| `writer_loop()` | 聚合 JSONL、处理 short write/EINTR、更新 written 计数 |
| `flush_batch()` | 到字节阈值或最长等待时间就 write；区分用户态flush与实际持久化 |
| `sync_checkpoint()` | 后台 fdatasync/fsync 并更新 durable 边界；失败标 incomplete |
| `rotate_segment()` | 完成旧分卷校验、持久化、重命名；开启新 partial 分卷 |
| `update_integrity()` | 记录 gap/overflow/parse/disk errors 的计数和范围；不能只用最后一句 warning |
| `finalize_session()` | 接收生产者 END，排空、持久化、封存、最终完整性判定 |
| `publish_health()` | 1Hz 发布日志状态，不在生产者关键线程打印错误 |

### 8.2 推荐参数初值

| 参数 | 初值/规则 |
|---|---|
| `runtime_log_enabled` | true；可用于 A/B，关闭日志不得改变控制结果 |
| `runtime_log_root` | `/home/jayson/kuka_ram_ws/data/runtime_logs`；Linux 文件系统 |
| `runtime_log_socket` | `/tmp/kuka_runtime_log_<run_id>.sock`；校验路径长度与唯一性 |
| `runtime_log_buffer_bytes` | 8MiB 总预算起点；各级配额明确 |
| `runtime_log_batch_bytes` | 64KiB |
| `runtime_log_flush_period_ms` | 100；低流量下不等到64KiB才写 |
| `runtime_log_sync_period_ms` | 1000；它是目标周期，不是硬件断电零丢失保证 |
| `runtime_log_rotate_bytes` | 64MiB 起点 |
| `runtime_log_shutdown_timeout_ms` | 5000；超时保留 partial/incomplete |
| `runtime_ui_period_ms` | 1000 |
| `latency_publish_period_ms` | 300 |

### 8.3 文件与恢复要求

- 默认不在线压缩；只导出六类数据，吞吐通常不足50KiB/s，无需先引入gzip到采集链。
- 完成分卷后可由独立、低优先级导出任务压缩；不可回到 UI 线程 gzip 全部内存历史。
- `.partial` 代表未正常封存。恢复工具逐行报告坏尾行，可导出可恢复前缀，但不擅自原地修复用户日志。
- 原子替换 manifest 时，持久化临时文件并正确处理 rename/目录持久化；不能仅以 rename 成功宣称断电可恢复。
- ENOSPC/EIO/权限错误：更新健康状态，保留能保留的内存队列；不自动删除旧实验，也不暂停/终止机器人。
- 两个 logger 使用同 run/output 必须由文件锁与会话锁拒绝重复启动；不 kill 对方进程。
- reconnect、logger crash、source crash 都要留下不能证明完整的状态，不能在下一次启动把历史 incomplete 改成 complete。
- 系统崩溃可能损失最后未持久化窗口；durable checkpoint 的范围应能在文件中或完整性摘要中核对。

## 9. rqt 与 system_manager：只降低显示频率

### 9.1 最重要的限制

`ui_panel.py::_update_ui()` 和 `_on_current_correction()` 目前包含真实控制流程：换头完成后的动作、位置到达判定、发送准备指令、print_test_busy 状态推进等。

不能通过把它们全部挂到1秒 timer 来实现 UI 1Hz；也不能在后台 ROS 线程直接操作 Qt widget。

### 9.2 建议拆分函数

| 旧入口 | 新职责划分 |
|---|---|
| `_on_status()` → `_update_ui()` | ROS 回调保存消息；提取必要控制事件到 Qt 线程的轻量处理入口；显示数据放 latest cache |
| `_update_ui()` | 分为 `_handle_runtime_control_state()` 与 `_render_runtime_status()`；后者1Hz |
| `_on_current_correction()` | 分为到位/流程判断与 `_render_current_correction()`；只有显示1Hz |
| `_update_latency()` | 去掉 `_append_diagnostic()`；更新缓存，1Hz统一渲染 |
| `_on_uart_log()` | 不再高频逐条 appendPlainText；消费1Hz聚合状态/有限事件摘要 |
| `_on_rsi_xml()` | 不再写正式日志；需要显示时每秒显示最新值，缓存有界 |
| `_append_diagnostic()` | 从六类正式运行日志主路径移除；不得继续暗中积累全量 UI/RSI 历史 |
| `_on_export_diagnostic_log()` | 改为请求封存/导出 recorder 的分卷，异步完成，不依赖 UI 内存日志 |
| `_spin_once()` | 不能再承担完整日志；需要独立处理 ROS 回调与Qt生命周期，见下 |
| `shutdown_plugin()` | 正确停止 UI 自己拥有的 executor/thread；不得误销毁 rqt 共享 node |

### 9.3 ROS executor 与 Qt 线程规则

推荐为遥测 UI 订阅创建专用 ROS node 与 executor 线程，不直接把 rqt 框架提供的 context node 迁移到另一 executor。控制相关既有订阅如迁移，也必须明确 node ownership、service future、shutdown 的归属。

后台回调只能更新受控缓存或发送 Qt queued signal。不要为250Hz位置消息每条都排入一个绘图 signal；但是到位这种短暂事件不能因 latest-only 覆盖而漏掉。

最低实现要求：

1. 把位置到达/换头条件判断提取成可单测状态逻辑，与 Qt 渲染分离。
2. 用有序、轻量的控制事件传递状态转移；每个转移一次，确认阈值沿用原值。
3. 普通观测只更新 latest cache，渲染 timer 1000ms读取。
4. 不把控制命令发布移进日志进程。
5. 用户按钮点击、停止、错误提示不被1Hz渲染timer吞掉；“每秒更新”针对回传显示，不是人为延迟交互事件。

### 9.4 system_manager_node

第一版不改变其原有控制/健康推导频率。`publish_ui_status()` 包含心跳失效状态推进，所以不能只把 `ui_publish_period_ms` 改为1000。

UI 从该输出及时处理必要控制状态，1Hz渲染。如果确实要减少其向显示层发送的消息，新增独立 `/runtime/ui_status` 聚合出口；原有 `/ui/status` 依赖先完整枚举并保持行为。

### 9.5 旧 DiagnosticLog 处理

`diagnostic_log.py` 可保留给显式离线工具/旧测试，但默认 UI 会话不再向其追加非白名单历史。若保留旧调试模式，必须默认关闭、独立目录、标 test/debug，不能在正式导出中混入。

优先删除默认路径的调用，而非让 append 成为空实现却在 UI 文案中继续显示“完整日志已记录”。

## 10. 固件协议：分频、来源身份与兼容

### 10.1 消息安排

第一版保留既有 `STAT`、完整 `ESTAT`、`USTAT` 的名字和已有 key；新增热帧 `ESTAT_H`，并为周期遥测追加元信息。

建议统一新增 key：

```text
boot_id=<启动标识> sample_seq=<本流采样编号> sample_us=<MCU单调微秒>
reset_epoch=<工具账本代次> active=<0|1>
```

boot_id 在启动初始化一次，不每帧随机产生；可使用启动随机nonce并注明它不是严格全球唯一ID。sample_seq 按 boot/tool/流计数，在生成快照时递增，不能仅发送成功才递增。reset_epoch 在真正完成账本原点重建时递增，不在收到reset请求时提前增加。

这里的“流”具体定义：同一工具的ESTAT_H与完整ESTAT共用一条ESTAT采样序列，full是该序列的一种帧型；USTAT使用独立全局序列。cold记录只是full帧的投影，因此其sample_seq通常跳过中间hot编号，不能把这些预期跳号报成丢包。hot投影检查ESTAT全序列连续性；cold检查full帧覆盖和1Hz间隔。工具reset改变reset_epoch，但ESTAT sample_seq在同一boot内继续递增，不清零，避免将账本复位和遥测重启混淆。

active/reset_epoch 只作为调度与关联元信息；不加入业务 data 的新曲线字段。

### 10.2 调度表

| 流 | 周期 | 说明 |
|---|---:|---|
| 每个受监测工具完整 ESTAT | 1000ms | full帧产生一份hot和一份cold正式记录 |
| 活跃工具 ESTAT_H | 200ms时间网格的其余槽位 | full槽位不重复hot；总计约5Hz |
| 空闲工具 | 只保留full 1000ms | 无E时仍有快照 |
| USTAT | 1000ms | 全局单份，不能绑定当前工具或挤出活动 |
| STAT | 1000ms | 保留UI/现有控制状态用途 |
| EACK | 保留现有最多约20Hz逻辑 | 不改成每个E都ACK |
| EVACK/EVDONE | 事件触发 | 不能等待下个status槽位 |

双工具原则：至少覆盖当前工具、仍在减速/清队列的旧工具；建议两工具各1Hz完整快照，任何活跃工具提升到5Hz。这里的1Hz/5Hz是**每工具**频率，不允许交替工具后各自频率减半。

因此双工具输出会比之前单工具带宽估算更高，必须按最终格式重新计数。若真实工作约束只允许一个活跃工具，也仍需要证明切换期间旧工具状态不会消失。

### 10.3 示例（格式示意，不是实测数据）

```text
ESTAT_H tool=2 state=RUN target_steps=1000 submitted_steps=990 last_seq=200 ff_sps=800.000 v_sps=850.000 fault=0x00000000 boot_id=... sample_seq=... sample_us=... reset_epoch=... active=1
```

完整 ESTAT 保留既有字段以兼容旧显示，但正式日志过滤掉非白名单字段。新增字段可能使完整帧超过当前512B缓冲，必须实际测试最坏长度，不能假定仍能容纳。

EV/EVACK/EVDONE 既有前几个位置字段和时间含义保持兼容。boot/reset关联可通过周期快照与host会话关联；若需要在事件行尾追加元信息，先验证host旧解析器容忍尾部字段，不改变第一个MCU时间字段的语义。

### 10.4 缺少新元信息的旧固件

host可解析旧ESTAT/USTAT，但标记 source_timestamp/sample_seq unavailable，不把host接收编号冒充MCU编号。仍能记录旧字段，但不能通过新采样频率/完整性验收。旧固件模式必须在manifest中可见。

## 11. 固件实现：文件、函数和任务

### 11.1 文件建议

```text
components/serial_reader/
  serial_reader.c                 # 现有解析、控制分发保留
  serial_reader.h
  telemetry_scheduler.c          # 新增：分频与快照
  telemetry_scheduler.h
  uart_tx_dispatch.c             # 新增：单一UART TX拥有者
  uart_tx_dispatch.h
  CMakeLists.txt
components/motor/
  extruder_ctrl.h                 # 观测结构必要字段
  extruder_ctrl.c                 # 只增加观测/代次，不改规划算法
main/main.c                      # 明确启动顺序
```

### 11.2 `extruder_get_status()`

在现有短临界区复制所需状态。必要时扩展 `extruder_status_t` 中仅供调度的：ui_active、reset_pending、reverse_braking、reset_epoch、sample时间。

- 原始 sample_us 定义为状态复制的近邻时刻。若在锁内取 esp_timer 时间，测量额外临界区开销；不在锁内格式化、分配或发送。
- 状态字段应来自一次 coherent snapshot，避免分别调用得到不同规划周期的target/submitted。
- 不因为快照函数被调用而更改运动状态。
- reset_epoch只在原有真实reset完成处更新；对sync路径是否改变原点逐条核实，不根据函数名猜测。

### 11.3 新 `telemetry_is_active(snapshot)`

不能仅 `state == RUN`。至少包含：

- target != submitted；submitted != completed；queue_depth > 0；
- abs(v_sps)高于原有运动epsilon；
- ENABLE_WAIT/ACCEL/RUN/DECEL/DIR_CHANGE/RESETTING；
- UI运动、反向制动、reset pending；
- 最近有效host E仍在活动窗口，或host_hold_active且属于活跃挤出会话。

不能只靠enabled（可长期使能），也不能永远把没有运动的HOLD算作活跃。建议单独维护最后活动时刻，短滞回避免200/1000ms来回切换；初值500ms，需要测试。空闲转活跃要在50ms内重新评估并生成首次样本；不能等完剩余1秒睡眠。

### 11.4 `status_task()` → `telemetry_scheduler_task()`

- 现有温度/风扇/限位采样与STAT构造分离为 `build_ui_stat()`，只在1Hz槽运行。
- 新增 `sample_extruder(tool)`、`build_estat_hot()`、`build_estat_full()`、`build_ustat()`。
- 使用独立next_due时间管理各流；调度器可每20–50ms检查，不每次把所有UI传感器重新采样。
- 到期时产生新快照，不从上次缓存改sample_seq冒充新采样。
- 任务超时错过多个槽时不密集补发旧样本；直接生成当前样本并记录missed/deadline计数。
- full槽位取代hot槽位；实际full延迟不应悄悄导致下个hot多等一周期。
- USTAT使用独立deadline，不因切头、无E、HOLD或事件等待停发。
- 所有字符串格式化在临界区之外；支持足够缓冲并检测snprintf返回长度。

### 11.5 `send_status_buffer()`

当前代码在溢出时强行补换行并发送被截断的帧。这会让host误以为完整帧缺了若干字段。

改为：格式化长度超界时不发送伪完整帧，增加format_overflow计数，供UI/完整性诊断；修正缓冲/格式确保正常及规定极值测试均不溢出。不能仅依赖丢弃策略而不处理最大帧长度。

### 11.6 `uart0_write()` / `send_uart_line()` / 新TX dispatcher

目标：只有 `uart_tx_task()` 调用底层 `uart_write_bytes()`。其他任务生成完整消息后非阻塞提交。

建议函数：

| 函数 | 用途 |
|---|---|
| `uart_tx_dispatch_init()` | 静态或一次性分配队列/槽位，初始化健康计数 |
| `uart_tx_submit_event()` | EVACK/EVDONE/已有EVERR，最高优先级FIFO |
| `uart_tx_submit_eack()` | EACK，中优先级；保留原20Hz上限 |
| `uart_tx_submit_telemetry()` | 定期快照，带deadline/生成时间 |
| `uart_tx_task()` | 单一串口发送者，选择下一完整帧并送驱动 |
| `uart_tx_get_health()` | 非阻塞读取drop、最长排队、deadline miss等 |

硬要求：

1. 不在command_dispatch、RMT callback、extruder_rt中等待TX队列空间。
2. 同一事件EVACK必须先于其EVDONE发送，队列优先级不能把DONE排到ACK前。
3. 不把一条文本帧分成可与其他帧交织的多个片段；UART帧必须完整串行。
4. 不盲目一次性将整个低优先级队列灌满驱动TX ring。必须限制已提交未排空低优先级字节，使事件最多等有限个正在发送的帧。
5. 底层阻塞只允许发生在TX任务；明确driver ring和线速对最坏不可抢占时间的影响。若使用有限超时的排空检测，也只能在TX任务中。
6. 控制事件队列不能通过“只留最新值”覆盖。验收范围内保证零丢失；极端溢出时显式计数，维持原有host超时/故障行为，绝不伪造完成。
7. 遥测过期可以丢弃，但sample_seq缺口与计数必须可观察，且该次采集不能判达标。
8. 不改变事件被接受/执行/完成的时间语义：ACK/DONE的MCU时间在事件逻辑发生处生成，不能在延后TX时重写成发送时间。
9. 不通过无界增加驱动缓冲“解决”阻塞；缓冲越深，事件头阻塞可能越长。

队列/任务优先级初值：TX任务core1，中等优先级（例如4），低于serial_rx(7)、parse/dispatch(6)，与原有PID/运动任务关系需实测；scheduler保留低优先级。不要把TX调得比接收和extruder_rt更高来掩盖拥塞。

原有 `uart0_write()` 如改成异步入队，它的ESP_OK语义将变为“成功排队”，不是“已交给UART驱动”；必须枚举所有调用点并明确替换接口，不能保留误导性返回语义。

### 11.7 `handle_extrude_cmd()` 与 `handle_event()`

- `extruder_set_absolute_um_at()` 调用及last_e更新保持原位置。
- EACK的50ms限频条件不变，只把发送路径改成有界提交；计数中区分产生、排队、发送失败。
- `handle_event()` 原有switch/sync/reset等待是控制行为，本次不因为TX改造而重写为另一状态机。
- cutter完成回调同样改走事件TX队列，不在其回调内等遥测发送锁。
- `g_uart_tx_mutex` 若不再需要，移除前确认所有UART写入统一由TX任务拥有；不能残留旁路直接uart_write_bytes。

### 11.8 `app_main()` 与构建

推荐顺序：原UART驱动初始化 → TX dispatcher资源/任务就绪 → 原extruder与电机初始化 → 原RX/parse/dispatch启动 → telemetry scheduler启动 → 其余现有任务。

保持现有启动限位检查与控制准备顺序，不让更早启动的接收任务绕过原有约束。资源创建失败需明确处理；不能在TX任务未创建时让上层调用空队列。

更新serial_reader/CMakeLists.txt注册新文件和依赖。保持sdkconfig主频160MHz、115200波特率、RMT/运动参数不变；性能不达标再提出有证据的独立调整。

## 12. 采样间隔与时间准确性合同

### 12.1 不混淆四种时间

1. MCU snapshot时间：sample_mcu_us。
2. host看到完整UART行的时间：host_rx_mono_ns。
3. collector收到记录的时间：collector_mono_ns（可仅用于健康统计）。
4. writer写入/持久化时间：仅用于写盘延迟与durable边界。

正式曲线优先按源端采样时间画；UI时间和文件行出现时间不能冒充采样时间。host与MCU跨时钟关联仅按事件/序号或明确的时钟模型，不能直接相减。

### 12.2 频率验收建议

- 活跃hot：目标200ms；稳定活跃区间相邻真实样本不得超过250ms；切换边界单独报告首样本延迟。
- idle hot/cold/USTAT：目标1000ms，按完整会话覆盖计数，报告p50/p95/p99/max及超期次数。
- 必须明确1Hz允许的调度抖动。建议首版验收将1000ms作为目标、1050ms作为报告用超期阈值；这不是对用户最低频率的隐式放宽。若用户要求硬性每相邻间隔≤1000ms，应使用更短内部周期预留余量，并重新预算带宽。
- latency：目标300ms；建议报告330ms超期次数；不通过同一缓存的额外触发发布增加平均频率。
- 样本数、最大间隔和缺口必须同时报告；不能只给全程平均Hz。
- 两工具分别计算；run/boot/reset分别分段；原本不在采集会话内的停机时间不能混入分母，也不能随意删去会话内断档。

## 13. 资源与硬件预算

### 13.1 host估算

以未压缩JSONL估算：hot280B×5Hz、cold180B×1Hz、USTAT180B×1Hz、latency280B×3.33Hz、E160B/包、事件200B/记录。

| 场景 | 估计日志速率 | 每小时 | 8小时 |
|---|---:|---:|---:|
| E3.33Hz，事件1条/s | 3.4KB/s | 12MB | 0.10GB |
| E250Hz，事件10条/s | 45KB/s | 161MB | 1.29GB |

该表为单工具高频遥测基线；增加另一工具1Hz或5Hz后重新算。50KiB/s作为第一版设计点，最终以实际schema编码长度核实。

当前host实测配置：i7-13620H，10核16线程，约32GB内存；容器可见8逻辑CPU、约11.7GiB内存。新增日志不要求硬件升级。记录进程初始内存预算64–128MiB，SSD预留10GB以上。

每条处理100μs这一假设下，270条/s约占单核2.7%；这不是已测CPU结果。必须测ring捕获开销与logger实际CPU，不能以平均总CPU低证明RSI没受影响。

### 13.2 固件预算

- 当前目标ESP32-S3，160MHz、4MB Flash、PSRAM未启用、FreeRTOS tick1000Hz。
- 新TX栈/队列/快照空间建议合计预留16–32KiB内部RAM。
- 原有line/command两个128项队列的载荷合计约52KiB；LVGL池48KiB，双显示局部缓冲约6.25KiB，另有多个任务栈与驱动。
- 512KB片上SRAM不等于可用heap；必须测minimum free internal heap、largest free block、stack high-water。
- 不使用普通ELF size的text/data/bss简单求和断言实时空闲内存；也不能用旧build产物代替新固件运行测量。

### 13.3 UART预算

115200/10=11520B/s/方向。此前单工具、hot220B×4+full403B×1+STAT200B+USTAT100B+EACK60B×20≈2783B/s（24%）。

新增boot/sample元信息、双工具、实际最坏数值都会增加帧长，执行者必须重新格式化计算：

```text
TX占用 = Σ(实际最坏帧长 × 频率) / 11520
不可抢占时间 = 已提交未发完字节 / 11520
```

E250Hz且23B/包时host→MCU约50%；40B/包约87%。上下行分开计算。不因磁盘写入很小就忽略UART下行压力；不未经验证直接提高波特率。

芯片规格来源：<https://www.espressif.com/en/products/socs/esp32-s3/>。硬件规格是官方事实；本节资源配额是初始工程预算，不是性能保证。

## 14. 验证工具与自动化测试清单

### 14.1 新增离线检查器 `check_runtime_log.py`

只读默认行为，输入一个run目录，输出终端摘要及可选报告文件。不能默认修复/截断日志。

建议函数：

- `read_manifest()`：版本、period、producer、工具换算、complete标记。
- `iter_records()`：逐行严格JSON与schema验证，报告行号/offset；坏行不被悄悄忽略。
- `check_whitelist()`：data字段集合逐kind精确检查。
- `check_sequences()`：producer epoch、MCU boot/tool/sample流、重复、回绕、缺口。
- `check_sampling_intervals()`：按活动/空闲/工具分层统计，不拿重复值判断是否新采样，应使用sample_seq/time。
- `check_event_pairs()`：EV→ACK→DONE关联，重复、缺失、顺序异常，分别比较同一时钟域。
- `check_e_target_alignment()`：按tool/reset/last_seq关联host成功E和MCU target，使用会话记录的steps/mm与正确舍入；不能要求每个E都有ESTAT快照。
- `check_integrity_counts()`：produced/enqueued/received/written/END与drop对账。
- `check_tail()`：partial与完整卷末尾、manifest完整性。

交叉验证能力限制：EACK限频且ESTAT只有5Hz，所以日志只能核对被快照覆盖的已接受目标，不能证明每个250Hz E都被MCU逐包接受。报告必须说明这一边界，不伪造逐包MCU ACK。

### 14.2 host核心单测

| ID | 内容 | 通过条件 |
|---|---|---|
| H01 | 白名单与JSON类型 | 六类精确字段；额外字段不落盘；NaN→null/invalid；int64/E精度保持 |
| H02 | ring边界 | 空/满/回绕/多轮；实际并发模型无竞态；满立即失败并计数 |
| H03 | 数据来源时间 | callback与writer人为延迟不改变源stamp |
| H04 | E发送结果 | 正常/短写/失败各一条；commit条件不变；抑制包不生成发送记录 |
| H05 | 协议解析 | full/hot/USTAT、缺字段、未知key、超长、负步数、hex fault、旧固件 |
| H06 | epoch与关联 | 双工具、reset、reboot、seq回绕、重复seq不串联 |
| H07 | IPC反压 | logger慢/消失/重启时内存有界，关键producer不阻塞，缺口可见 |
| H08 | writer异常 | short write/EINTR/ENOSPC/EIO；不输出complete假象 |
| H09 | 生命周期 | 正常END排空；异常退出保留partial；两个logger争锁拒绝重复 |
| H10 | latency定时 | 只300ms定时产生快照；EACK不额外发布；陈旧/无效/负sentinel正确 |
| H11 | 双输出隔离 | DDS publisher故意变慢，IPC日志仍可运行；IPC慢不阻塞控制 |
| H12 | 文件恢复 | 尾部坏行准确报告；不自动修改原文件 |

### 14.3 固件可主机运行的行为测试

优先抽取纯函数/状态调度并用fake clock/FreeRTOS stub运行，不要求为本方案立即接硬件。

| ID | 内容 | 通过条件 |
|---|---|---|
| F01 | 采样调度 | active 5Hz、idle 1Hz、cold1Hz、USTAT独立1Hz；full不重复hot |
| F02 | 活动边界 | 起动/停止/HOLD/减速/换向/未排空/换头/reset均符合规则 |
| F03 | 双工具 | 各自频率正确，切换旧工具仍有必要样本 |
| F04 | 时间与epoch | sample在采样时递增；发送丢弃保留缺口；reset只在完成时换代 |
| F05 | 格式长度 | 所有合法极值与最长state/ID不截断；overflow计数可见 |
| F06 | TX调度 | ACK早于同事件DONE；低优先级不会无限占据驱动；无帧交织 |
| F07 | TX拥塞 | producer不等；控制事件零丢失设计负载；超载显式报告 |
| F08 | 原有控制回归 | E/RESET/SYNC/CUT原行为一致，不改变运动算法与RMT账本 |

现有 `tools/test_axis_target_steps.py`、`test_tool_change_sequence.py` 是实际C函数的host harness，可作为风格参考。不要用只搜索字符串的测试替代调度/TX行为测试。

### 14.4 UI回归

- 1秒最多一次周期数值/文本渲染；不会累积250Hz绘图signal或无限文本历史。
- 日志运行不依赖rqt；UI暂停渲染、打开对话框、导出大文件时日志持续。
- 当前 `shutdown_plugin()` 会停止launch并发送关闭加热；测试“关闭UI日志仍运行”时不能误以为现有业务要求允许生产者继续工作。应分别测试独立启动的producer/logger、UI只断开订阅，以及正常UI关闭带来的控制停机和日志排空。
- 到位判定阈值0.03、换头后续动作、busy标志、服务future、暂停/恢复保持原语义；1Hz显示不能使动作多等一秒或漏掉短暂到位。
- rqt共享node不被新executor销毁；启动/关闭多次不遗留线程、订阅或socket。
- 原测试 `test_rqt_context_node_lifecycle.py`、`test_print_test_temperature_threshold.py`、`test_mode_selection_layout.py` 中相关行为要检查，必要时更新被新架构替代的断言但保留业务覆盖。

### 14.5 既有测试处理原则

- 保留 `uart_bridge/test/test_extrusion_wire.cpp` 对canonical精度/去重的覆盖。
- `test_uart_extrusion_boundary_contract.py` 目前断言TX日志在write前；该断言与本次准确TX结果记录目标冲突，应改成“串口成功决定commit、日志不影响结果”的行为断言，不为了满足旧断言保留错误路径。
- reset旧测试失败是预先存在的不一致；先记录baseline，再围绕现有已确认EVDONE语义更新测试。不能把它算作本次引入，也不能静默删除。
- `test_diagnostic_log.py` 验证旧内存压缩类，不证明新采集链无损；保留/迁移时明确职责。

## 15. 集成测试执行方法与命令模板

以下命令供执行agent核对实际环境后使用。本文件未运行构建、烧录或真实运动测试。

### 15.1 host构建与测试

先核实已安装ROS发行版和setup路径；本次发现Humble的rclpy安装，但docker exec默认环境并未设置ROS_DISTRO。不要只凭环境变量为空就安装另一套ROS。

在 `kuka_drivers_mounted` 内运行：

```bash
cd /home/jayson/kuka_ram_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to \
  runtime_logger uart_bridge control_center my_project_ui my_project_startup
source install/setup.bash
colcon test --packages-select \
  runtime_logging_core runtime_logger uart_bridge control_center my_project_ui
colcon test-result --verbose
```

新包名以最终实现为准；编译失败保留完整输出。不要删除整个build/install/log来消除残留目标；如确需隔离构建，先说明原因及路径，避免破坏用户环境。

### 15.2 伪串口集成测试

使用专用临时目录与PTY对；不要复用当前 `/tmp/hst`、`/tmp/fake_host` 等未知归属的socket/串口，也不连接真实 `/dev/ttyUSB0`。

- 测试进程使用独立 `ROS_DOMAIN_ID`，明确source setup。
- fixture输出真实版本协议，字段与sample_seq/time随虚拟状态变化；不能只加一个SEQ而所有业务字段固定就宣布控制观测达标。
- 生成E250Hz、EACK20Hz、hot5Hz、cold/USTAT1Hz、latency3.33Hz、事件突发。
- 注入暂停、双工具、reset、负E、乱序/重复事件、断线和尾部半帧。
- 明确发送ground-truth计数并在结束等待drain后对账。
- 单次至少30分钟；长时间内存与轮转验证建议2小时以上，执行时约定时长而非本文件自动启动长测。
- PTY只验证软件路径，不证明USB、UART FIFO或实板任务调度性能。

### 15.3 固件构建

在 `esp-idf-dev` 的实际仓库内，先确认已有ESP-IDF环境，再执行纯host tests与 `idf.py build`。只build，不附带flash/monitor；需要实板验证时另行确认设备端口及授权。

保留编译版本和生成bin的hash。记录板上运行版本时必须有真实读取/启动信息，不能仅把本地HEAD当作已烧录版本。

### 15.4 故障注入范围

只在隔离测试进程使用限速/模拟writer、临时文件系统、模拟错误或受控停止。不得故意填满用户系统盘，不能为了测ENOSPC消耗真实实验目录剩余空间。

collector崩溃测试、生产者崩溃测试与正常停止测试分开；每次检查manifest和partial状态是否如实反映结果。

## 16. 实时性验收与实验有效性

### 16.1 正式采集验收

在规定设计负载、健康磁盘、无故障注入条件下：

- 所有生产者有START/END、版本与来源身份。
- 六类业务data字段严格符合白名单；没有完整raw UART/RSI/XML/温度历史。
- 采样频率按第12节逐流逐工具达标，且源样本编号连续。
- 必需消息捕获、传输、写盘无drop；正常会话无坏行。
- 事件关联完整，重复能识别；E的成功/失败/抑制计数正确。
- 结束后文件记录数与各级账本一致，manifest可判complete。
- latency字段失效时明确null/invalid，而不是补零；旧固件信息不足不得标全功能验收通过。

### 16.2 A/B方法

同一硬件、轨迹、工具、温度工况、网络与CPU配置下比较：

A. 新代码日志关闭；B. 新代码日志开启；必要时增加原基线代码，区分重构本身与写盘开销。

采集：RSI周期/回复间隔p50/p95/p99/max、E写入及MCU接收间隔、事件ACK/DONE延迟、MCU2ms控制周期、UART异常计数、CPU/heap/stack高水位、日志队列深度和writer尾延迟。

这些性能测量可进入独立测试报告/临时trace，不因此扩大日常正式业务日志字段。若缺少测量点，需要新增默认关闭、测试专用instrumentation，并明确自身开销。

### 16.3 建议初始门槛（待基线校准）

- 日志捕获新增开销：目标host关键路径p99≤20μs；不得出现由日志引入的毫秒级等待。
- MCU采样复制临界区：目标远小于2ms控制周期，记录实测max；不在临界区做字符串工作。
- RSI不新增deadline miss；p99/最大周期不能仅靠平均值掩盖恶化。相对变化与绝对阈值按现有设备合同设定，不凭空宣布通用硬实时标准。
- 事件队列不丢ACK/DONE；新增尾延迟必须受已提交帧长度约束并与基线比较。当前完整帧约30–35ms，新增元信息后重新算，不承诺零额外串行等待。
- 健康磁盘下，捕获到write目标p99≤200ms；目标每秒durable checkpoint。fsync实际耗时另报。
- UI仅1Hz周期渲染，日志开启不增加其高频signal积压。
- 满负载MCU运行无新增UART overrun、cmd/line drop、RMT错误，内部heap和任务栈留有明确余量。

以上数字为工程验收起点，不是已经测得的能力。执行agent应先报告基线，再说明是否需要调整；不得在测试失败后私自放宽门槛。

## 17. 推荐实施顺序与每阶段交付

### 17.1 startup与UI启动参数的文件修改

- `my_project_startup/launch/startup.launch.py::generate_launch_description()`：新增logger节点和独立UI聚合节点；同一次launch生成唯一run_id并传给uart、latency、logger；加入第8节参数；统一latency默认值300ms。
- 不能分别在每个Node参数表达式里随机生成run_id，否则同一次启动会出现多个会话。若使用OpaqueFunction等机制，在launch上下文一次性生成并传播。
- `my_project_ui/my_project_ui/ui_panel.py` 的 `_LAUNCH_PARAM_SPECS`/实际默认参数表中，把latency默认值与launch保持一致；日志根目录、启用状态、录制健康只提供必要操作，不暴露无意义的队列实现细节给普通用户。
- `my_project_startup/package.xml` 声明新运行依赖；各新包install其可执行文件、配置、检查脚本。
- `control_center/CMakeLists.txt`/`package.xml` 为latency目标链接runtime_logging_core，不把新日志依赖错误地加到所有控制目标上。
- logger的shutdown协调要有明确拥有者；可由专用launch管理逻辑或已测试的producer END机制完成。UI导出只封存当前分卷，不结束生产者或改变打印会话。
- 避免启动脚本额外拉起旧uart_log_sink；识别旧进程归属后由用户决定是否停掉，不能在新节点启动时扫描并kill同名进程。

### 17.2 分阶段实施

| 阶段 | 修改范围 | 退出条件 |
|---|---|---|
| P0 基线 | 两仓状态、构建/运行版本、现有测试、未知进程归属 | 基线报告，记录预先存在失败 |
| P1 合同与纯组件 | schema、whitelist、ring、IPC协议、解析器、日志检查器 | 纯单测和schema样例通过 |
| P2 独立logger | collector/writer/session/integrity/health/export | 回放、慢盘、崩溃、尾行、双实例通过 |
| P3 host UART接入 | 源时间、E结果、事件、后台分流；不改MCU | PTY验证控制结果一致，旧固件标能力不足 |
| P4 latency与UI | 300ms、age/valid、1Hz渲染与控制逻辑拆分 | UI流程不回退、日志不依赖UI |
| P5 固件观测与TX | hot/full调度、sample元信息、单TX任务 | host harness与构建通过，资源预算更新 |
| P6 两端集成 | 新固件模拟/实板、launch生命周期 | 字段/频率/计数端到端通过 |
| P7 实板A/B | 获授权后进行真实负载测试 | 形成实时性与完整性验收报告 |

每阶段保持可审阅提交。可以先完成host再兼容旧固件，避免两边一起改后无法定位。不要在P3顺便重写RSI，或在P5顺便改电机控制参数。

launch的正常启动：logger先建立会话/socket，生产者启动时获得同一run_id；logger未就绪时允许通信按既有行为启动但标日志不可用，不能谎称从头完整。

正常停止：停止生产者输入→排空生产者日志→END→logger排空/持久化→结束。ROS launch并发发SIGTERM时，需要专门验证结束协调；不能仅靠进程列表排列假定logger最后退出。若协调失败保留incomplete，不延长实际紧急停止。

回退：保留日志禁用参数；回退遥测固件时host标legacy能力，不改原控制协议。任何失败后改变执行方案遵守用户审批要求。

## 18. 最终交付清单

- [ ] 两个实际仓库分别有清晰diff和git status，没有修改切片器复制代码。
- [ ] 新模块、参数、消息、线程/队列归属和生命周期有实现文档。
- [ ] 正式日志只有六类业务数据，其他状态仅服务1Hz UI。
- [ ] 没有日志磁盘/JSON/socket/DDS等待被新增到UART/RSI关键路径。
- [ ] 逐包E准确对应发送结果，事件ID/time不来自UI推断。
- [ ] 固件活跃/空闲/双工具频率、full替代hot、样本时间与epoch明确。
- [ ] USTAT无挤出时仍连续；未用重复缓存伪造有效样本。
- [ ] latency保持明确估计口径，处理陈旧/无效/回绕/reset，不混淆host与MCU时钟。
- [ ] UI控制流程与渲染拆分，rqt节点所有权/线程退出有测试。
- [ ] writer批量追加、短写、fsync、轮转、唯一实例、坏尾行与incomplete处理有测试。
- [ ] 报告完整测试命令、结果、基线失败及未验证事项；不把纯软件测试冒充实板结果。
- [ ] 提供一个隔离模拟run样例和check_runtime_log报告，明确标synthetic。
- [ ] 实板版本、固件hash、资源/串口预算和A/B证据齐全后，才宣布现场验收完成。

## 附录 A：执行 agent 可直接使用的任务摘要

请在 `/home/jayson/kuka_ram_ws`（容器 `kuka_drivers_mounted`）与 `/home/jaysonbai/esp/IDF_Test`（容器 `esp-idf-dev`）实现本文件方案。先核对适用指令和仓库状态；不要修改切片器中的上位机复制目录。

核心工作是将日志从UI及关键通信同步路径剥离，新增有界采集/独立写盘；只保存指定六类业务字段，其他回传1Hz显示；固件提供活跃5Hz/空闲1Hz热样本、1Hz冷样本与USTAT，事件即时上报，保留原控制协议与运动算法。

先做纯组件/回放和PTY验证，再做固件host harness及构建；未经当时明确授权，不自动烧录或驱动真实设备。按第17节分阶段提交与报告，保留预先存在测试失败，测试失败后不得静默换实现方式或放宽验收。

需要特别防止的错误：把UI控制回调整体降为1Hz；将旧STAT缓存当成逐包host E；把TX尝试当成成功；丢失记录却显示complete；日志缺口后补旧样本；用“可靠DDS”替代端到端计数；用旧测试残留日志/二进制证明新实现达标。
