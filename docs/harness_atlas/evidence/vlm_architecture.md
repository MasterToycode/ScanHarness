# 当前 VLM 与控制边界审计

审计日期：2026-11-20。这是 embodied_ai 项目的扫描 harness，不是提供本次聊天界面的 DeepSeek Harness 内部架构。源码优先于旧报告。未启动 Isaac，未读取 API 密钥，未调用付费 API。

## 1. 三种入口不能混成同一实现

- 旧 M2 平台：`m2b/platform/runner.py` 的 `run_scan_episode()`，策略读 `ObservationBundle`，输出 `PolicyDecision / RobotAction`。
- 当前 v2：`agent_harness/scan_loop_v2.py` 的 `AgentScanLoopV2`，策略读 `ScanStateSnapshot`，输出 `ScanDecisionV2`，再桥接旧执行器。
- 当前真实 VLM：`agent_harness/vlm_live.py:803` 的 `RealVLMPolicy` 直接输出 v2 决策；`agent_harness/global_planner/policy.py:40` 的 `GlobalReconstructionPolicy` 继承它，但先产生 `GlobalPlanningIntentV1`，再编译成相同 v2 决策。Mock 不是 VLM。在线入口是 `scripts/run_m4_2_live_scan.py`。

## 2. 输入是 messages，不是 Python 对象直传

`agent_harness/global_planner/policy.py:61-103` 构建 `[{role:'system', content:system_prompt}, {role:'user', content:[{type:'text',text:JSON字符串}, {type:'image_url',image_url:{url:'data:image/png;base64,...'}}]}]`。system prompt 实际在 `agent_harness/prompts/global_reconstruction_v1.md`。

文本是再次投影/截断的摘要，不是完整 snapshot，也不是全量地图：

- snapshot：ID、map/env/state/evidence 四版本、步号、剩余预算。
- target_map / environment / robot：数量、范围、当前位姿、有效性与不可用项。
- evidence_aggregates / worst_patches / regions：三族证据、最差 patch、已观测/未知 region；候选包含 ID、来源、增益、成本、可行性、目标 patch/region、相机/底盘位置、距离先验。
- history / evidence_refs_available：近期决策、失败与增益、停止拒绝、可引用证据 ID。
- Global policy 额外带 multires、observation_quality、reliability_memory 和输出契约。

`agent_harness/vlm_live.py:1062-1195` 默认候选14、最差patch8、已观测/未知区域各10、历史6、证据引用最多60。排序先 surface gain，再 total gain，再低成本。候选 feasible=None 是未检查，不等于 true，序列化器只排除 False。

不直接传全量 RGB/depth 数组或百万点 NPZ。PNG 图片是实际渲染/降采样输入；当前构造器默认最多4张，global 工厂默认5张，必须以一次调用的 run_meta 为准，不能把数字当永久常量。`agent_harness/vlm_live.py:993-1035` 和 `:787-800` 读取PNG，缩最长边到768，再编码；渲染失败诚实退化为无图。

## 3. 工具仍然是输入的一部分

`agent_harness/vlm_live.py:297-418` 注册10个只读工具：get_map_summary、get_patch_quality、get_frontiers、get_candidate_views、get_robot_state、get_region_evidence、get_world_summary、get_multires_summary、get_scan_history、get_local_surface。

`get_local_surface` 可补查局部体素中心与可用fine cells，不是整幅原始RGB点云，也没有GT；schema limit<=400。候选工具服务端上限15。调用返回 `{versions:{map_version,env_version,state_version,evidence_version},data:...}`；工具审计 `{name,arguments,ok,error,versions}` 与工具结果不是同一个对象。见 `agent_harness/vlm_live.py:293-294`、`:424-439`。

函数调用协议：模型发 assistant.tool_calls → 服务器解析 arguments 并执行白名单只读函数 → role=tool,tool_call_id,content=JSON字符串 → 再请求模型。单次工具结果文本最多12000字符。默认最多3轮工具，耗尽后催交最终JSON。原理在 `agent_harness/vlm_live.py:1235-1280`。

HTTP body 为 `{model,messages,temperature,max_tokens,thinking,response_format:{type:'json_object'},stream:false,tools?,tool_choice?}`，发到 `/chat/completions`；Authorization只在HTTP header，不放网页或样本。见 `agent_harness/vlm_live.py:1356-1411`。

## 4. 输出有三层，不能只展示一个 candidate_id

1. API 外壳：`choices[0].message.content` 是JSON文本，可能有 reasoning_content；usage 与 finish_reason 属于服务端响应，不是重建质量。
2. GlobalPlanningIntentV1：schema=`m4-2.3b.intent.1`，prompt_version=`global_reconstruction_v1`，intent_id / snapshot_id / agent_name；assessment 包含状态、structural_gaps、uncertain_regions、quality_conflicts、evidence_refs；global_goal 包含目标region/patch、priority、expected_evidence；planning 包含strategy、reasoning_summary、information_needed、next_action、candidate_id；completion_assessment 包含recommendation、unresolved_requirements、confidence。`confidence` 此契约必须为null，不能当质量概率。见 `agent_harness/global_planner/contracts.py:283-304`、`:324`。
3. 编译后的 ScanDecisionV2：schema_version / decision_id / based_on / reconstruction_assessment / action / evidence_refs / stop_recommendation / reason / agent_name / capability_notes / confidence。action 只允许SELECT_VIEW、REVISIT_REGION、EXPAND_CANDIDATES、STOP_COMPLETE、STOP_BLOCKED。完整可选字段见 `agent_harness/decisions.py:141-225`。

`agent_harness/global_planner/compiler.py:193-326` 在严格模式把证据、region、patch、candidate绑定到本快照。`agent_harness/global_planner/policy.py:106-184` 在丢弃未知字段前扫描低级控制字段；服务器生成ID，拒绝过期snapshot。旧直接决策适配器会重锚based_on，见 `agent_harness/vlm_live.py:1468-1474`，不要误写为两条路径都对模型原字段作相同处理。

保存的global_intent.json已经经过解析：服务端可能补上schema/prompt版本并重置intent_id/agent_name，不能称为逐字原始API输出。主页面另外提供完整response_raw对应的 [API响应外壳](<../samples/raw_api_response.json>) 和 [原始content解码对象](<../samples/model_output.json>)；响应中的usage只表示token用量。

## 5. 模型“说得对”与“能执行”是两个判定

`agent_harness/decisions.py:442-451` 逐项检查 format / snapshot_id / versions / candidate_exists / candidate_feasible / no_control_fields / evidence_refs / action_payload / stop_evidence / blocked_evidence。证据ID存在只证明引用存在，不能验证自由文本描述的语义是否真实；旧真实输出里就有patch描述和引用不完全一致的问题。

通过validator后才进入Executor/MotionBackend；底盘A*、机械臂IK、限位和粗净空由程序完成，不由VLM写轮速/关节命令。执行器允许重试/备选，失败被记录；质量不通过不融合。StopGuard另有否决权，STOP_BUDGET、STOP_EXECUTION_FAILURE、STOP_BLOCKED均不等于重建完成。当前代码有shadow/budget/enforce模式，不能不查配置就声称StopGuard永远强制拦截。

## 6. 真实样例与可复现边界

主页面使用同一episode的step0：`m431_GT_A2_20261119_191030`。snapshot、global_intent、编译后decision与execution均有本地文件；名称带GT只表示该实验后来做了离线GT评价，不表示GT输入了策略。

完整历史HTTP messages并不一定已持久化。request_log只存元信息与digest，run_meta只存工具调用参数与版本；不能由此逆推出所有历史tool响应。因此主页面的 `vlm_context_reconstructed.json` 是**当前序列化器对已保存snapshot的离线重建**，不是声称捕获了当时完整线上请求。没有任何API调用。StepRecorder启用且存在request.json时可获得脱敏messages，但不是所有旧episode都有。

真实图像来自该步attempt目录，页面内嵌原PNG，不做重新渲染。输入截图上的热力图是算法代理，不是GT误差图。

**该样例的点云图片实际为空**：保存的 `pointcloud_views.png` 三个子图均标注 `no_points`，虽然snapshot的accumulated_points=14907、surface_voxels=760。说明这张输入图片没有呈现那些点，不能据此说VLM看到了完整三维点云，也不能反过来说全局地图为空。仅凭此图不能确定历史传参链哪一步丢了points；本次保留原证据，没有补画一张图冒充历史输入。

## 7. 审计完整性

`request_log.json` 每一轮写同名文件，最终保留最后一轮元数据；不能据它声称记录了整个对话。`run_meta.json` 的images.sha256是base64 payload字符串sha256前16位（`agent_harness/vlm_live.py:1017`附近），不是PNG文件完整sha256。本文另算文件级sha256并保存在source_manifest.json。

目录无.git，无法给commit级可验证身份。Archify只校验图的schema/布局/浏览器；源码论据由独立本地引用与哈希清单提供。审计不是完整形式证明，净空近似也不是连续碰撞安全证明。
