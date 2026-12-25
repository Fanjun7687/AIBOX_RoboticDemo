# 机械臂通讯改造评估：串口 → TCP/IP（v0.1）

> 2026-12-25 ｜ 依据：`docs/机械手臂采购信息.md`（睿尔曼 RM65-B / 越疆 CR5A / 法奥 FR3C，
> 三家均为**纯以太网 TCP/IP**，无串口方案）
> ｜ 结论先行：**改造难度低-中，架构零重构**——现有 comm 层的 Transport + Protocol
> 双层适配器就是为此预留的；每厂商实现约 1.5~3 人日，推荐先定品牌再写主实现

## 一、现有通讯架构（改什么、不动什么）

```
RobotController (robot/controller.py)          ← 不动
  └─ ArmProtocol (comm/protocol.py, 抽象)      ← 不动（接口本就是厂商无关的）
       ├─ MockJsonProtocol ── MockTransport ── MockArmDevice   ← 不动（52 项测试契约）
       ├─ GenericSerialProtocol ── SerialTransport(pyserial)   ← 占位，暂不实现
       ├─ + TcpTransport（新增）                                ← 新增
       └─ + RealMan/Dobot/Fairino Protocol（新增，按选定品牌）   ← 新增
  装配点: core/app.py::_build_comm()           ← 小改（新增分支）
```

**不动清单**（占全部代码 ~90%）：RobotController、tools/agent/harness（安全门控）、
grounding/标定、detector/camera、VLM 链路、全部 52 项测试、verify 脚本。

**新增/小改清单**：

| 项 | 内容 | 工作量 |
|----|------|--------|
| `comm/transport.py` + `TcpTransport` | socket 连接/断线重连/行式 request()（sendall + recv until `\n`） | 0.5 天 |
| `config/settings.py` | `arm.protocol` 增加 `realman / dobot / fairino`；新增 `TcpConfig`(host/port/timeout)；`SerialConfig` 保留 | 0.5 h |
| `core/app.py::_build_comm()` | 新增厂商分支 | 0.5 h |
| 厂商 Protocol（三选一先做） | 见下表 | 1~2 天/家 |
| 测试 | mock 全链回归 + 厂商协议的帧格式单测（对 canned 响应） | 0.5 天 |

## 二、三家逐个评估（与现有 ArmProtocol 接口的匹配度）

现有接口：`handshake / move_joints(joints, speed) / gripper_set(angle) /
read_gripper_angle / estop`——**位置式指令**，与开环手眼标定前提一致。

| | 睿尔曼 RM65-B（首推） | 越疆 CR5A/CR3A | 法奥 FR3C |
|---|---|---|---|
| 协议形态 | JSON over TCP（臂=Server, :8080） | ASCII 指令 over TCP（:29999 使能 / :30003 运动） | XML-RPC + 独立 TCP 状态流（8ms） |
| 与 `Transport.request()` 匹配 | ✅ 几乎完美（请求-响应式 JSON 行） | ✅ 29999/30003 完美契合（发一行回一行） | ❌ XML-RPC 不走行式 Transport——但 ArmProtocol 不依赖 Transport，直接用 stdlib `xmlrpc.client` 即可 |
| 额外线程 | 无 | ⚠ 需后台线程读 30004 状态流（夹爪状态/到位判断的唯一数据源） | ⚠ 同样有 8ms 状态流线程 |
| move 阻塞语义 | `Movej_Cmd` 支持阻塞参数 | 30003 默认执行完才返回 | `MoveL` 阻塞至到位 |
| 难度 | ★★☆（1~1.5 人日） | ★★☆~★★★（1~2 人日，含状态流线程） | ★★★（1~2 人日，XML-RPC + 状态流） |
| 备注 | 也可直接用官方 `robotic_arm_package`（本质同 JSON） | 最简单，一条字符串就动 | stdlib 自带 xmlrpc.client，零新依赖 |

## 三、四个必须想清楚的技术点

1. **阻塞式运动与超时**：真机的 MovL/Movej 指令执行完才返回（数秒级），
   `TcpTransport.request()` 的 timeout 必须按运动时长放宽（建议 30~60s 可配），
   与 Mock 的"立即返回"语义不同——**mock 契约不用改**（时序差异由真机协议层吸收）。
2. **状态流线程（越疆/法奥）**：30004 等状态流是主动推送不是请求-响应，需要
   守护线程 + `struct.unpack` 一次解包定长帧（8ms 一帧）+ 最新值缓存。
   睿尔曼轮询式则不需要线程。**我们只用它做夹爪回读与到位校验，不上传高频数据**。
3. **夹爪映射**：PGI-140/RH56 经各臂的工具口接口控制（越疆 29999 有夹爪指令、
   睿尔曼 JSON 有夹爪 API、法奥 SDK 有夹爪方法）。现有"角度抽象"
   （open=90°/closed=10°，阈值 22° 判持物）需在每家 Protocol 里做一次
   角度↔百分比/毫米的线性映射，`is_holding` 的判定阈值随夹爪实测调整。
4. **急停**：`estop()` 映射到各厂商软急停（如越疆 `ClearAlarm`/使能断开、
   睿尔曼运动取消）；**物理急停按钮照装不误**（采购文档 §四.5 的安全要求），
   SafetyHarness 的 fail-closed 门控逻辑一行不动。

## 四、与现有设计前提的契合验证

| 设计前提 | 现状 | TCP/IP 改造后 |
|---------|------|--------------|
| 位置式指令（开环标定前提） | MockJsonProtocol 位置式 | ✅ 三家原生支持关节角/笛卡尔位姿目标 |
| 任务级节奏（秒级技能） | 125Hz 状态流足够 | ✅ 采购文档 §三.3：高频插补留在臂控制器，AIBOX 只发任务级指令——正是我们的分层 |
| 机械臂型号未定、适配器隔离 | ArmProtocol 抽象就位 | ✅ 换厂商=换一个 Protocol 实现，上层零改动 |
| AIBOX 网络规划 | 单机单网口假设 | 采文档 §三.1：Genio Pro 双 2.5GbE——网口 B 静态 IP 直连机械臂，网口 A 走相机/VLM，天然隔离 |

## 五、建议路径（与采购节奏对齐）

1. **先借样机**（越疆官网明确免费试用；睿尔曼/法奥可短租）——用两周联调再定采购，
   规避几万元试错成本（采购文档 §四.3）
2. 样机到手 → 按该品牌写主 Protocol 实现（另两家留接口）+ TcpTransport + 配置分支
3. `run --simulate` 全链回归（mock 契约 52 项测试必须原样通过）→ 真机单指令冒烟
   → 手眼标定 → 真机全链
4. 采购文档问的"要不要写 ArmAdapter 三家实现"——**不需要照它的形状来**：
   我们已有等价物（ArmProtocol + RobotController），只填厂商实现即可

## 六、遗留事项

- 具体品牌未定（睿尔曼 vs 越疆 vs 法奥），主实现等样机/订单确定后启动
- 夹爪品牌（大寰 PGI-140 / 因时 RH56 / 慧灵）与臂的接口关系待样机实测
- `GenericSerialProtocol`（串口占位）保留不动——若最终厂商恰好提供串口/RS485
  （Modbus-RTU）方案，路径仍在
