# M4-2.2A 数据完整性报告

范围：`agent_harness/recording/integrity.py` 的 `SessionIntegrityValidator`，以及真实 Isaac 会话与人为损坏会话的实测结果。**不包含**对旧 M3/M4 会话的重新评级（布局不同，见 §5）。

## 1 检查项（15 + 4）

| # | code | 检查 | 触发场景 |
|---|---|---|---|
| 1 | `file_unparseable` | JSON/NPZ 可解析 | 截断、写坏 |
| 2 | `schema_mismatch` | `step.json` schema 版本与 episode 一致 | 跨版本混用 |
| 3 | `duplicate_id` | 同 episode 内 decision/snapshot/observation/execution id 唯一 | 重试覆盖 |
| 4 | `decision_ref_missing` | decision 引用的 snapshot 存在于本步 | 旧 bug 错链 |
| 5 | `observation_ref_missing` | observation 引用的 frame 存在 | 步号错位 |
| 6 | `execution_ref_missing` | execution 引用 decision 存在 | 执行裸记录 |
| 7 | `map_chain_broken` | before/after 的 content_sha256 与 map store 链一致 | 手工改图 |
| 8 | `version_not_monotonic` | map/env/state/evidence 版本在 episode 内严格递增 | 跨进程复用 |
| 9 | `rejected_attempt_unrecorded` | 被拒 attempt 有 validation 记录 | 只存成功决策 |
| 10 | `sha256_mismatch` | 文件字节哈希与 `step.json.sections` 一致 | 内容被改 |
| 11 | `missing_file` | 每步必需文件齐全 | 删件/未写完 |
| 12 | `orphan_file` | 目录里没有未登记的产物 | 残留 tmp |
| 13 | `partial_write` | 无 `*.tmp-partial` | 进程中断 |
| 14 | `map_store_inconsistent` | `maps/<tag>/index.json` 与 steps 引用一致 | 版本链断开 |
| 15 | `episode_mismatch` | 目录 tag 与 `episode.json` 一致 | 拷错目录 |
| 16 | `empty_session` | 至少一步 | 空目录 |
| 17 | `missing_hash` | `require_hashes=True` 时每文件有哈希 | 旧格式 |
| 18 | `path_not_relative` | `sections` 路径为相对路径 | 绝对路径泄漏 |
| 19 | `report_write_failed` | 报告可写 | 权限问题 |

## 2 状态判定

- **CORRUPTED**：存在不可解析文件（`file_unparseable`）或字节哈希不匹配（`sha256_mismatch`）等"内容被破坏"的 error。
- **INCOMPLETE**：内容可解析但缺件、链断、版本不单调、被拒 attempt 未记录、残留写。
- **COMPLETE**：无 error（允许 warning，如 `missing_optional_section`）。

报告写 `<session>/session_integrity_report.json`，含 `episode_id/status/checked_files/issues/counts/generated_utc/report_path`。

## 3 真实 Isaac 会话

会话：`runs/m4_2_2a/drill/clean`（源自 `m4_2_2a_isaac3b_20261119_011549`，3 步、mock_vlm、真实融合）

| 指标 | 值 |
|---|---|
| 状态 | **COMPLETE** |
| 检查文件 | 45 |
| issues | 0 |
| 会话文件 | 71 |
| 会话字节 | 5,238,781 B |
| 平均文件 | 73,788.5 B |
| 校验耗时 | 0.5411 s |
| map npz | 3 个，40,888 B |
| map 加载 | 0.0173 s |

ID 抽样：`obs_m4_2_2a_isaac3b_20261119_011549_64a4591b_s0000_f000000`、`dec_..._s0000_a00`、`snap_..._s0000_m0001`；版本 map 2/3/4、env 0/1/2、state 1/2/3、evidence 1/2/3。

## 4 损坏注入（drill）

脚本 `_scratch/drill_m4_2_2a_integrity.py`；结果 `runs/m4_2_2a/drill/drill_results.json`；四份副本互不影响，原会话未被修改。

| 场景 | 注入 | 结果状态 | codes | issues |
|---|---|---|---|---|
| corrupt_npz | 截断 `steps/step_0001/sensor/observation.npz` 到一半 | **CORRUPTED** | `file_unparseable`, `sha256_mismatch` | 2 |
| missing_artifact | 删除 `steps/step_0002/motion/execution.json` | **INCOMPLETE** | `missing_file` | 1 |
| interrupted_write | 写 `steps/step_0000/sensor/observation.npz.tmp-partial`（内容 `half`） | **INCOMPLETE** | `orphan_file`, `partial_write` | 2 |
| clean | 无注入 | **COMPLETE** | — | 0 |

结论：校验器能区分"坏内容"与"缺内容"，且不会把残留写当成完整。

## 5 旧数据兼容

- 跑前跑后 `runs/m3_2_2/scan_session`：**922 文件 / 120,213,575 B**，逐字节一致（未被新代码写入）。
- 旧会话布局无 `steps/step_NNNN`，新 validator 会给 `empty_session`/`missing_file`，**不会误判为损坏**，也不会修改文件；旧会话继续由 `ScanSession` 的原有读取路径使用。
- M3-1/M3-2/M4-2/M4-2.1 的产物目录未删除、未覆盖。

## 6 已知缺口

1. 进程崩溃（SIGKILL/断电）后的半写文件未做专门测试；当前只覆盖"残留 tmp"与"截断内容"。
2. 真实 Isaac 跑只有 3 步，未触发第 5 步 checkpoint，因此"真实地图 checkpoint 全量耗时"未实测（合成测试覆盖）。
3. 真实轨迹中没有"被拒 attempt"，`rejected_attempt_unrecorded` 只在单测中验证。
4. `map_chain_broken` 比较的是数组内容哈希；若有人同时改 `map_after.npz` 与 `step.json` 哈希，校验器无法发现（无外部签名）。
5. `require_hashes=True` 对旧格式不适用，旧会话不进新校验器。
