"""Build a local, offline architecture atlas. No simulator or API is invoked."""
from pathlib import Path
import base64, hashlib, html, json, re, shutil, sys
import markdown
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
SAMPLES = OUT / 'samples'
SAMPLES.mkdir(exist_ok=True)
from agent_harness.vlm_live import RealVLMConfig
from agent_harness.global_planner.policy import GlobalReconstructionPolicy
EP = 'm431_GT_A2_20261119_191030'
SESSION = ROOT / f'runs/m3_2_2/scan_session/run_{EP}/{EP}'
ATTEMPT = ROOT / f'runs/m4_2/{EP}/vlm/step_000/attempt_00'
SNAP_PATH = SESSION / 'snapshots/snap_000_map0001.json'
snapshot = json.loads(SNAP_PATH.read_text(encoding='utf-8'))
intent = json.loads((ATTEMPT / 'global_intent.json').read_text(encoding='utf-8'))
decision = json.loads((SESSION / 'decisions/int_decision_s000.json').read_text(encoding='utf-8'))
execution = json.loads((SESSION / 'execution_results/exec_step000.json').read_text(encoding='utf-8'))
raw_response = json.loads((ATTEMPT/'response_raw.json').read_text(encoding='utf-8'))
model_output = json.loads(raw_response['choices'][0]['message']['content'])
policy = object.__new__(GlobalReconstructionPolicy)
policy.config = RealVLMConfig()
remaining = (snapshot.get('task_state') or {}).get('remaining_budget')
context = json.loads(policy._context_text(snapshot, {'step':0, 'remaining':remaining, 'stop_denials':[]}))
# This is pure serialization of a historical snapshot, not a replayed API request.
for name, value in [('vlm_context_reconstructed', context), ('snapshot_full', snapshot), ('global_intent', intent), ('decision_v2', decision), ('execution', execution), ('raw_api_response', raw_response), ('model_output', model_output)]:
    (SAMPLES / f'{name}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
assert snapshot['metadata']['snapshot_id'] == intent['snapshot_id'] == decision['based_on']['snapshot_id']
assert snapshot['metadata']['map_version'] == decision['based_on']['map_version']

# Small independently recomputed pixel example, never presented as a saved raw cloud.
import numpy as np
SENSOR_PATH=ROOT/'runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/steps/step_0000/sensor/observation.npz'
with np.load(SENSOR_PATH,allow_pickle=False) as z:
    depth=z['depth']; mask=z['target_mask']; rgb=z['rgb']; intr=z['intrinsics']; pose=z['pose_mapping']
    fx,fy,cx,cy,width,height=intr.tolist()
    pixels=np.argwhere(mask & np.isfinite(depth) & (depth>0))[:3]
    rows=[]
    for v,u in pixels:
        d=float(depth[v,u]); optical=np.array([(int(u)-cx)*d/fx,(int(v)-cy)*d/fy,d])
        world=pose[:3,:3]@optical+pose[:3,3]
        rows.append({'pixel_uv':[int(u),int(v)],'depth_m':d,'rgb_uint8':rgb[v,u].tolist(),'point_optical_m':optical.tolist(),'point_world_m':world.tolist()})
    sensor_example={'provenance':'Independently recomputed from recorded sensor arrays; not a saved original _points slice. Float64 arithmetic here; live accumulator casts float32.','source':str(SENSOR_PATH.relative_to(ROOT)).replace('\\','/'),'source_sha256':hashlib.sha256(SENSOR_PATH.read_bytes()).hexdigest(),'arrays':{k:{'dtype':str(z[k].dtype),'shape':list(z[k].shape)} for k in z.files},'intrinsics_order':['fx','fy','cx','cy','width','height'],'intrinsics':intr.tolist(),'T_world_from_camera_optical_mapping':pose.tolist(),'first_3_valid_target_pixels':rows}
(SAMPLES/'sensor_point_example.json').write_text(json.dumps(sensor_example,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def esc(s): return html.escape(str(s))
def link(path, line=None, label=None):
    p = ROOT / path
    href = p.resolve().as_uri() + (f'#L{line}' if line else '')
    return f'<a class="source" href="{href}" target="_blank" rel="noopener">{esc(label or path)}{":"+str(line) if line else ""} ↗</a>'
def sources(*items): return '<p class="sources">'+' · '.join(link(*i) for i in items)+'</p>'
def code(value):
    text = json.dumps(value, ensure_ascii=False, indent=2) if not isinstance(value,str) else value
    return '<pre tabindex="0"><code>'+esc(text)+'</code></pre>'
def detail(title, content, open_=False): return f'<details {"open" if open_ else ""}><summary>{esc(title)}</summary><div class="detail-body">{content}</div></details>'
def md_file(name):
    p = OUT/'evidence'/name
    text = p.read_text(encoding='utf-8')
    def resolve_md_link(m):
        raw=m.group(1)
        if '://' in raw or raw.startswith('#'): return m.group(0)
        path, sep, fragment=raw.partition('#')
        resolved=(p.parent/path).resolve().as_uri() + (sep+fragment if sep else '')
        return '](<'+resolved+'>)'
    text=re.sub(r'\]\(<([^>]+)>\)',resolve_md_link,text)
    # Link literal code-path references to current local source bytes.
    def ref(m):
        raw=m.group(1); hit=re.fullmatch(r'([\w./\\-]+\.(?:py|json|md|yaml|npz|toml|jsonl))(?::(\d+)(?:[-–](\d+))?)?',raw)
        if hit and (ROOT/hit[1]).exists(): return link(hit[1],int(hit[2]) if hit[2] else None,raw.split(':')[0])
        return m.group(0)
    text=re.sub(r'`([^`\n]+)`',ref,text)
    return markdown.markdown(text,extensions=['tables','fenced_code'])

def image(kind, title):
    p=ATTEMPT/f'{kind}.png'
    b64=base64.b64encode(p.read_bytes()).decode()
    return f'<figure><button class="image-open" data-image="{kind}" aria-label="放大{title}"><img src="data:image/png;base64,{b64}" alt="真实发送给VLM的{title}，来自{EP}第0步" loading="lazy"></button><figcaption>{esc(title)} · 实际输入 PNG</figcaption></figure>'

nodes=[
 ('sensor','01','采一帧','RGB + 深度 + 目标 mask','actual FK → mapping pose'),
 ('maps','02','更新几何','累积 RGB 点 + Target / Env','质量闸通过才写目标图'),
 ('world','03','整理成状态','世界模型 + 证据 + 候选','有版本的摘要，不是全图'),
 ('vlm','04','选择下一步','VLM / Greedy / Mock','只读状态，输出结构化意图'),
 ('guard','05','校验与准许','Compiler + Validator + StopGuard','引用 / 版本 / 候选 / 终止证据'),
 ('motion','06','执行与反馈','A* + IK + 运动后再采集','执行失败 ≠ 完成')]
node_desc={
 'sensor':('观测不是一张彩色截图','度量输入是光轴Z深度（米）、内参fx/fy/cx/cy、目标掩码与实际FK相机位姿。mapping必须用actual，不允许无效时拿planned或GT补位。语义掩码来自仿真oracle annotator，尚非真实分割网络。',sources(('m2b/platform/camera_pipeline.py',1),('m2b/platform/observation.py',1))),
 'maps':('一份原始点云，两张体素图','目标像素反投影后追加到_points/_colors；TargetEnvMap还把射线经过区域标FREE、目标/环境命中标SURFACE。原始点与体素中心不同，没有ICP、TSDF或自动补全。',sources(('m2b/platform/isaac_sim.py',646),('m2b/mapping/target_env.py',1),('m2b/mapping/voxel_map.py',1))),
 'world':('把全局状态压缩成可读快照','证据层只读几何；候选生成器结合patch、方向缺口、frontier和旧视角池。世界模型分目标、环境、机器人三层。SnapshotBuilder再打包预算、历史、证据和候选，并限制数量。',sources(('agent_harness/scan_loop_v2.py',823),('agent_harness/world/snapshot.py',470),('agent_harness/viewpoint_manager.py',209))),
 'vlm':('策略不创造地图，也不控制电机','真实策略消费JSON文本、可选PNG、白名单只读工具。global路径先输出GlobalPlanningIntentV1，再编译ScanDecisionV2；直接deepseek路径输出ScanDecisionV2。Mock和Greedy也走可校验契约。',sources(('agent_harness/vlm_live.py',803),('agent_harness/global_planner/policy.py',40))),
 'guard':('ID正确，不代表推理内容已经证真','Compiler核对引用与目标，Validator检查10类约束，StopGuard按运行模式处理完成建议；随后执行器再规划和检查。引用存在并不能证明自由文本对patch的描述正确。',sources(('agent_harness/decisions.py',442),('agent_harness/global_planner/compiler.py',193),('agent_harness/scan_loop_v2.py',1277))),
 'motion':('最终由传统程序驱动物理机器人','Executor与MotionBackend把候选相机目标转成底盘路径和机械臂解。限位与粗净空是近似检查，不是完整连续无碰撞证明。运动后取actual位姿、检查观测、融合并记录，进入下一轮。',sources(('agent_harness/executor.py',1),('agent_harness/motion_wiring.py',1),('m2b/motion/astar.py',1)))}

svg='<svg class="system-map" viewBox="0 0 1060 440" role="img" aria-labelledby="maptitle mapdesc"><title id="maptitle">六步主动扫描闭环</title><desc id="mapdesc">观测到几何、状态、策略、校验、运动后回到观测；节点可点击查看职责。</desc><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="currentColor"/></marker></defs><g class="wires">'
for d in ['M320 110H380','M670 110H730','M885 178V258','M730 330H670','M380 330H320','M140 258V178']:
    svg+=f'<path d="{d}" marker-end="url(#arrow)"/>'
svg+='</g>'
positions=[(10,45),(390,45),(740,45),(740,265),(390,265),(10,265)]
for n,(x,y) in zip(nodes,positions):
    ident,num,title,sub,note=n
    svg+=f'<g class="node {"selected" if ident=="maps" else ""}" id="node-{ident}" role="button" tabindex="0" data-node="{ident}" aria-label="{num} {title} 查看职责" aria-pressed="{"true" if ident=="maps" else "false"}" transform="translate({x},{y})"><rect width="310" height="132" rx="6"/><text class="n-num" x="20" y="30">{num}</text><text class="n-title" x="58" y="30">{title}</text><text class="n-sub" x="20" y="70">{sub}</text><text class="n-note" x="20" y="105">{note}</text></g>'
svg+='<text class="map-caption" x="530" y="218" text-anchor="middle">下一步依赖最新地图，不是预排动作册</text></svg>'
mobile_nodes='<div class="mobile-flow">'+''.join(f'<button data-node="{n[0]}"><span>{n[1]}</span><b>{n[2]}</b><small>{n[3]}</small></button>' for n in nodes)+'</div>'

meta=snapshot['metadata']
input_extract={k:context[k] for k in ['snapshot','target_map','output_contract']}
input_extract['candidates_first_1']=context['candidates'][:1]
intent_extract={k:intent[k] for k in ['schema_version','prompt_version','snapshot_id']}
intent_extract['assessment_excerpt']={'reconstruction_state':intent['assessment']['reconstruction_state'],'structural_gaps':intent['assessment']['structural_gaps'][:1]}
intent_extract['planning']=intent['planning']
intent_extract['completion_assessment']=intent['completion_assessment']
decision_extract={k:decision[k] for k in ['schema_version','decision_id','based_on','action','reconstruction_assessment','stop_recommendation','confidence','validation']}

body='''<a class="skip" href="#main">跳至正文</a>
<aside class="rail"><a href="#overview" class="brand">embodied<span> / atlas</span></a><p class="rail-note">主动三维扫描<br>实现与数据说明</p><nav aria-label="章节"><a href="#overview">01 总体闭环</a><a href="#data">02 地图与点云</a><a href="#quality">03 质量怎么算</a><a href="#vlm">04 VLM 输入输出</a><a href="#state">05 全局状态落盘</a></nav><div class="rail-bottom"><button id="search-open">查找章节 <kbd>Ctrl K</kbd></button><button id="theme" aria-pressed="false">切换深色</button><p>源码审计 2026.11.20<br>无模拟运行 · 无 API 调用</p></div></aside>
<main id="main"><section id="overview" class="overview"><header class="hero"><p class="eyebrow">EMBODIED AI / IMPLEMENTATION ATLAS</p><h1>一次观测，<br>怎样变成下一步行动。</h1><div class="hero-side"><p>把扫描 harness 拆到数据层。<br>先看闭环，再查看真实数组、评价公式和 VLM 消息。</p><a class="button primary" href="#data">先分清三种地图 ↓</a><p class="small">审计对象是本项目，不是聊天平台内部。</p></div></header>
<div class="map-toolbar"><p><b>当前主路径</b> · 点节点看职责</p><a href="architecture.html" target="_blank">打开完整交互图 ↗</a></div>'''+svg+mobile_nodes+'''
<div class="node-detail" id="node-detail" aria-live="polite"></div><div class="scope-line"><b>两条边界</b><p>GT 只用于离线评价，不进入地图与策略。VLM 只给高层决策，不能输出轮速、力矩或关节轨迹。</p></div></section>
<section id="data"><p class="eyebrow">DATA MODEL</p><h2>“全局地图”不是一个文件。</h2><p class="lead">至少要分清：带颜色的测量点、带状态的体素、以及给策略看的摘要。它们服务不同目的，也不能互相替代。</p>
<div class="spec-table"><table><thead><tr><th>表示</th><th>实际内容</th><th>不能代表什么</th></tr></thead><tbody>
<tr><th>累积 RGB 点云</th><td><code>_points: float32[N,3]</code> 世界坐标米<br><code>_colors: uint8[N,3]</code> RGB；有效目标帧追加</td><td>没有显式未知/自由空间；点多不代表覆盖更全</td></tr>
<tr><th>Target / Env 体素图</th><td><code>state</code> 三态 + <code>dirs</code> 方向位集 + <code>done</code> 支持标记；原点/分辨率/尺寸定义空间</td><td>不是TSDF、mesh或每体素RGB；表面点多为格心</td></tr>
<tr><th>World / Snapshot</th><td>目标、环境、机器人状态与证据/候选/历史的JSON摘要</td><td>不是全量数组备份；仅凭摘要不能恢复原始测量</td></tr></tbody></table></div>
'''+sources(('m2b/platform/isaac_sim.py',646),('m2b/mapping/voxel_map.py',1),('agent_harness/world/snapshot.py',470))+'''
<h3>真实地图，打开后就是这些数组。</h3><p>已保存的3步 Isaac 记录中，第0步融合前：14,907个累积RGB点落在760个SURFACE体素里。下面是同一步地图的元信息投影，不是完整地图内容。</p><pre tabindex="0"><code>dims:  int32[3]   = [200, 150, 90]
lo_m:  float64[3] = [-2.0, -1.5, -0.4]
res_m: float64[1] = [0.02]
state: uint8[2700000]    # 0 UNKNOWN / 1 FREE / 2 SURFACE
dirs:  uint32[2700000]   # 低26位：观察方向位集
done:  uint8[2700000]    # 0 / 1；方向支持条件通过
# state计数：UNKNOWN 2697487 / FREE 1753 / SURFACE 760</code></pre><p>全部数组都是一维展开，配合网格元数据才知道空间位置。完整来源与非零元素、两种delta示例在下方展开项。</p><h3>一个像素如何变成世界点？</h3><div class="formula">z = depth[v,u]<br>x = (u − cx) z / fx　　y = (v − cy) z / fy<br>p<sub>world</sub> = R<sub>world←optical</sub> p<sub>optical</sub> + t<sub>world←optical</sub></div><p>这里的 depth 是光轴Z深度，不是射线长度。位姿来自执行后的实际 FK。光学系 X右/Y下/Z前，世界系 Z上；USD 相机的轴转换必须显式处理。</p>
<div class="formula">i = floor((p − lo) / resolution)<br>flat = ix · (ny · nz) + iy · nz + iz<br>voxel_center = lo + (i + 0.5) · resolution</div><p>反投影保留测量坐标；体素图把空间离散成格子。把两者画在一起时，“格心偏差”不是反投影出错。</p>
'''+sources(('rgbd_recon/geometry.py',1),('rgbd_recon/transforms.py',1))+'''
'''+detail('展开：真实RGB-D像素、内参、4×4位姿，以及算出的前三个点','<p>取已记录sensor/observation.npz中前三个有效目标像素，按上式独立重算。不是声称从历史累积_points切下来的原始数组；此处float64演算，实时累积点会转float32。</p>'+code(sensor_example)+'<p><a href="samples/sensor_point_example.json" target="_blank">完整像素到世界点样例 JSON ↗</a></p>')+'''
<div class="notice"><b>最容易误判的图像</b><p>实时点云可能显示SURFACE体素中心，并用done/质量颜色着色；它不一定是原始RGB测量点。显示用点宽与外偏也不改变融合几何。</p></div>
'''+detail('展开：真实 NPZ 数组、更新规则、地图与状态文件',md_file('maps_state.md'))+'''
</section>
<section id="quality"><p class="eyebrow">MEASUREMENT, NOT APPEARANCE</p><h2>先问“完整吗”，再问“准吗”。</h2><p class="lead">好看的点云不是评价指标。离线有真值时计算几何误差与召回；在线没有真值时，只能收集观测支持、方向覆盖与跨视角一致性证据。</p>
<div class="quality-split"><div><h3>离线：有 GT 的几何评价</h3><p>令 P 为重建点，M 为GT三角网格，G 为其面积采样点。注意：本项目两个方向使用的距离对象不同。</p><div class="formula">d<sub>P</sub>(p) = min<sub>x∈M</sub> ‖p−x‖₂　到三角面<br>d<sub>G</sub>(g) = min<sub>p∈P</sub> ‖g−p‖₂　到重建点<br>Precision@τ = mean[d<sub>P</sub> ≤ τ]<br>Recall@τ = mean[d<sub>G</sub> ≤ τ]<br>F1 = 2PR / (P+R)　(P+R &gt; 0)</div><p class="small">本实现：P+R=0 时 F1=None；空重建时 P/R/F1 均为None。None表示不可用，不填成0。</p><p><b>Precision：</b>已重建点有多少贴近真值。<br><b>Recall：</b>真值表面有多少被覆盖。<br>只扫准一个小角落，可precision高而recall低。</p></div>
<div><h3>在线：没有 GT 的证据</h3><p>支持次数、独立方向、采样充分度、边界比例、跨视角残差、法向/平面稳定性、free↔unknown frontier。</p><div class="formula">est_coverage = n_done / n_surface<br>仅限已发现的表面，不是全物体覆盖率</div><p>UNKNOWN ≠ FREE。未看到的背面可能根本没进入分母。completeness_score、reliability_score 都是代理，不能读成“真实准确率”或“正确概率”。</p><div class="notice"><b>已有否定证据</b><p>M4-2.2B score 与 GT patch误差在该离线回放报告中的秩相关 ρ≈−0.18，关联弱。其排名实现未做并列平均，并非严格标准Spearman；结论也不评价另一公式的M3 reliability。不能包装成质量评估已解决。</p></div></div></div>
<h3>同一阈值下，算一遍就清楚。</h3><p>教学构造例，不是本项目实验结果：若三个重建点到GT三角面的距离为 [1, 3, 20] mm，四个GT点到重建距离为 [1, 2, 6, 30] mm，取 τ=5 mm：</p><div class="formula">Precision = 2/3　 Recall = 2/4<br>F1 = 4/7 ≈ 0.5714<br>Chamfer L1 = (8 + 9.75)/2 = 8.875 mm</div>
<p>Chamfer会被大误差拉高；再看当前实现输出的median / P90、法向一致性和密度。L2版本用距离平方，单位m²，不可与m直接混画。</p>
'''+detail('展开：精确公式、默认阈值、算法实现、真实报告与评价命令',md_file('quality.md'))+'''
</section>
<section id="vlm"><p class="eyebrow">MODEL BOUNDARY</p><h2>VLM 看到的不是你的整个 Python 内存。</h2><p class="lead">它拿到有边界的文本摘要、渲染PNG和只读查询工具。当前 global 路径返回“规划意图”，编译、校验通过后才成为可执行决策。</p>
<div class="protocol"><span>Snapshot</span><b>→</b><span>JSON文本 + PNG + Tools</span><b>→</b><span>Intent</span><b>→</b><span>DecisionV2</span><b>→</b><span>程序校验 / 执行</span></div>
<div class="notice"><b>真实样例的边界</b><p>下面采用同一 episode <code>m431_GT_A2_20261119_191030</code> 第0步。图像、意图、决策是保存的真实产物；输入文本是用当前序列化器对保存snapshot的离线重建，<b>不是</b>伪称抓到的完整历史HTTP请求。没有读取密钥或调用模型。</p></div>
<div class="tabs" role="tablist" aria-label="VLM 数据层"><button role="tab" aria-selected="true" aria-controls="panel-input" id="tab-input" data-tab="input">输入文本</button><button role="tab" aria-selected="false" aria-controls="panel-intent" id="tab-intent" data-tab="intent" tabindex="-1">模型意图</button><button role="tab" aria-selected="false" aria-controls="panel-decision" id="tab-decision" data-tab="decision" tabindex="-1">执行决策</button></div>
<div class="sample-panel" role="tabpanel" aria-labelledby="tab-input" id="panel-input"><h3>序列化到 user.content[0].text 的结构</h3><p>节选真实字段，未列出的字段不代表不存在。下面 <code>candidates_first_1</code> 是展示时的截取标记；实际wire字段名为 <code>candidates</code>。</p>'''+code(input_extract)+'''<p>完整重建文本：<a href="samples/vlm_context_reconstructed.json" target="_blank">输入 JSON ↗</a> · <a href="samples/snapshot_full.json" target="_blank">完整 Snapshot ↗</a></p></div>
<div class="sample-panel" role="tabpanel" aria-labelledby="tab-intent" id="panel-intent" hidden><h3>解析后保存：GlobalPlanningIntentV1</h3><p>下面是保存意图的节选，不是逐字网络输出。服务端会补schema/prompt版本、重置intent_id与agent_name；assessment_excerpt是页面截取，原字段为assessment。自然语言是模型判断，不是GT核验事实。</p>'''+code(intent_extract)+'''<p><a href="samples/global_intent.json" target="_blank">完整保存意图 JSON ↗</a> · <a href="samples/model_output.json" target="_blank">模型原始content解析结果 ↗</a> · <a href="samples/raw_api_response.json" target="_blank">真实完整API响应外壳 ↗</a></p><p>API外壳中 <code>choices[0].message.content</code> 的类型是字符串；对它json.loads后才得到意图对象。usage是token用量，不是重建质量。</p>'''+detail('展开：这次模型原始content解码后的完整对象',code(model_output))+'''</div>
<div class="sample-panel" role="tabpanel" aria-labelledby="tab-decision" id="panel-decision" hidden><h3>编译后：ScanDecisionV2</h3><p>真实记录节选。validation是session额外记录，不是ScanDecisionV2构造器的字段。候选ID与快照版本绑定。</p>'''+code(decision_extract)+'''<p><a href="samples/decision_v2.json" target="_blank">完整决策 JSON ↗</a> · <a href="samples/execution.json" target="_blank">实际执行结果 JSON ↗</a></p></div>
<h3>这一步真正发送的图片</h3><p>点击放大。热力图是算法代理，不是隐藏的GT答案。<b>特别注意：本步保存的点云多视图确实标着no_points。</b>JSON报告14,907个累积点，并不保证该图片呈现了它们；这张图没有给模型传入点云形状。此处保留真实空图，不补画成历史输入。</p><div class="image-grid">'''+''.join(image(k,t) for k,t in [('rgb','RGB'),('pointcloud_views','点云多视图'),('completeness_heatmap','完整性代理热力图'),('candidate_distribution','候选分布'),('frontier_distribution','Frontier分布')])+'''</div>
'''+sources((str((ATTEMPT/'run_meta.json').relative_to(ROOT)),1),('agent_harness/global_planner/policy.py',61),('agent_harness/vlm_live.py',1356))+'''
'''+detail('展开：messages协议、10个工具、两种输出路径、安全边界和记录缺口',md_file('vlm_architecture.md'))+'''
</section>
<section id="state"><p class="eyebrow">STATE & PERSISTENCE</p><h2>全局状态是一组互相引用的账本。</h2><p class="lead">内存中的几何是当前事实；world/snapshot把它描述出来；memory/session/recording分别保存不同粒度。它们不是三个同时必开的同义目录。</p>
<div class="spec-table"><table><thead><tr><th>层</th><th>保存什么</th><th>恢复能力与限制</th></tr></thead><tbody>
<tr><th>内存 / live</th><td>simulator._points/_colors，TargetEnvMap.target/env，belief观测史，机器人、候选、证据和计数器</td><td>进程内状态；退出后是否可恢复取决于落盘</td></tr>
<tr><th>PersistentMemory</th><td>L1单帧观测 · L2地图NPZ · L3 agent状态/checkpoint · trace.jsonl</td><td>可恢复保存的地图/belief状态；不是把整个物理仿真进程冻结</td></tr>
<tr><th>ScanSession</th><td>world_states / snapshots / decisions / execution_results / candidates / metrics / environment_map</td><td>解释每次决策依据；snapshot是摘要，全量目标图另查memory/recording</td></tr>
<tr><th>StepRecorder</th><td>逐步sensor、robot、map before/after、delta、decision尝试、motion；clouds按保存开关可选；checkpoint与内容哈希</td><td>记录启用且完整时可校验地图重放；COMPLETE只说明记录完整，不说明扫描完成或点云准确</td></tr></tbody></table></div>
'''+sources(('agent_harness/memory.py',319),('agent_harness/world/session.py',1),('agent_harness/recording/schema.py',1),('agent_harness/recording/map_store.py',315))+'''
<h3>四个版本号各管一件事</h3><div class="version-row"><div><code>map_version</code><p>目标图 / belief推进</p></div><div><code>env_version</code><p>环境适配器检测变化</p></div><div><code>state_version</code><p>世界机器人状态推进</p></div><div><code>evidence_version</code><p>证据快照的版本</p></div></div><p>版本0不保证地图为空。适配器可能在已有初始图上开始计数。策略的快照过期时应重建/拒绝，不能把旧candidate拿去当新地图下的答案。</p>
<h3>一轮成功的顺序</h3><ol class="steps"><li><b>读最新观测并生成依据。</b>证据、候选、三层world和snapshot，绑定ID及版本。</li><li><b>策略提出高层动作。</b>失败/非法则重试或fallback；EXPAND扩池后重做决策；STOP按模式走终止闸。</li><li><b>程序执行并接收真实结果。</b>计划成功不等于到达成功，执行失败保留原因。</li><li><b>有效观测才改变几何。</b>融合后推进被动mirror、统计、落盘与GUI，再进入下一轮。</li></ol>
'''+sources(('agent_harness/scan_loop_v2.py',823),('agent_harness/scan_loop_v2.py',1061),('agent_harness/scan_loop_v2.py',1387),('agent_harness/scan_loop_v2.py',1511))+'''
<div class="notice"><b>当前实现与旧说明的差异</b><p>quality / reliability / multires 摘要已能进入Snapshot与Global VLM上下文。但“摘要可读”不等于“质量代理经过GT校准”，也不等于“多分辨率已替换原地图并驱动自适应扫描”。旧M3 evidence reliability已经参与候选与停止证据，不能笼统称所有质量都只做shadow。</p></div>
'''+detail('完整审计：地图 / 状态数据字典与真实数组',md_file('maps_state.md'))+'''
'''+detail('源码身份、可复现性与当前限制','<p>本项目没有Git仓库身份，不编造commit。此次引用当前磁盘源码，文件级SHA256保存在 <a href="source_manifest.json">哈希清单</a>。图的布局验证通过，不等于这些源码关系已由工具自动形式证明。</p><p>无ICP/SLAM/TSDF/mesh补全；没有完整自碰撞与连续轨迹保证。目标mask是仿真oracle。仿真GT与USD同源，离线精度不能当成独立真实传感器精度证据。</p><p>本次仅新增说明和审计产物，未修改算法、实验数据或密钥配置。Archify 3.0.1提示3.2.0可用，本次未自动升级。</p><p><a href="BUILD_SPEC.md">设计约定</a> · <a href="evidence/vlm_architecture.md">VLM审计</a> · <a href="evidence/maps_state.md">状态审计</a> · <a href="evidence/quality.md">质量审计</a></p>')+'''
</section><footer><span>embodied_ai / 实现说明，不是产品宣传</span><a href="#overview">返回闭环 ↑</a></footer></main>
<dialog id="search-dialog"><form method="dialog"><div class="dialog-head"><b>查找章节</b><button aria-label="关闭查找">关闭</button></div></form><label for="search-input">输入问题关键词</label><input id="search-input" type="search" placeholder="点云 / 质量 / VLM / 状态" autocomplete="off"><div id="search-results"></div><p class="small">↑ ↓ 选择 · Enter 打开 · Esc 关闭</p></dialog>
<dialog id="image-dialog"><form method="dialog"><button class="image-close">关闭图片</button></form><img id="large-image" alt=""></dialog>
'''
css='''/* Hallmark · genre: modern-minimal · macrostructure: Map / Diagram · theme: Cobalt local-docs · enrichment: real-data · nav: N3 · footer: Ft2 */
/* Hallmark · pre-emit critique: P5 H4 E4 S5 R5 V4 · offline system-font exception explicit */
:root{--paper:oklch(98.5% .004 250);--surface:oklch(96% .008 250);--ink:oklch(24% .02 258);--body:oklch(33% .018 257);--muted:oklch(47% .02 257);--rule:oklch(83% .015 250);--accent:oklch(48% .19 256);--accent-ink:oklch(99% .004 250);--graphite:oklch(23% .016 260);--code-ink:oklch(94% .01 250);--node:oklch(98.5% .004 250);--selected:oklch(94% .025 256);--font-display:Bahnschrift,'Microsoft YaHei',sans-serif;--font-body:'Segoe UI','Microsoft YaHei',sans-serif;--font-mono:Consolas,'Cascadia Mono',monospace;--s1:4px;--s2:8px;--s3:12px;--s4:16px;--s5:24px;--s6:32px;--s7:48px;--s8:64px;--s9:96px}
:root[data-theme=dark]{--paper:oklch(20% .016 255);--surface:oklch(24% .018 255);--ink:oklch(94% .01 250);--body:oklch(88% .012 250);--muted:oklch(74% .018 250);--rule:oklch(43% .02 250);--accent:oklch(78% .11 250);--accent-ink:oklch(20% .016 255);--node:oklch(24% .018 255);--selected:oklch(30% .04 256)}
*{box-sizing:border-box}html,body{margin:0;overflow-x:clip;background:var(--paper);color:var(--body)}html{scroll-padding-top:24px}body{font:16px/1.75 var(--font-body)}a{color:var(--accent);text-decoration-thickness:1px;text-underline-offset:3px}a:hover{color:var(--ink)}button,input{font:inherit}button,a.button{min-height:44px}button{border:1px solid var(--rule);border-radius:6px;background:var(--paper);color:var(--ink);cursor:pointer;padding:var(--s2) var(--s3)}button:hover{border-color:var(--accent)}button:active,a:active{opacity:.75}button:disabled{opacity:.55;cursor:not-allowed}:focus-visible{outline:2px solid var(--accent);outline-offset:4px}a.button,nav a,button{white-space:nowrap}h1,h2,h3{color:var(--ink);font-family:var(--font-display);font-weight:600;overflow-wrap:anywhere;min-width:0}h1{font-size:clamp(32px,3.8vw,56px);line-height:1.22;letter-spacing:-.035em;margin:var(--s3) 0}h2{font-size:clamp(26px,2.7vw,38px);line-height:1.35;letter-spacing:-.025em;margin:var(--s2) 0 var(--s5)}h3{font-size:22px;margin:var(--s6) 0 var(--s3);line-height:1.45}p{margin:var(--s3) 0;max-width:75ch}.small{font-size:13px;color:var(--muted)}.eyebrow{font-size:11px;letter-spacing:.13em;color:var(--muted);font-weight:600;margin:0}.rail{position:fixed;inset:0 auto 0 0;width:208px;padding:var(--s6) var(--s5);border-right:1px solid var(--rule);display:flex;flex-direction:column;background:var(--paper);z-index:20}.brand{text-decoration:none;font:600 18px var(--font-display);white-space:nowrap;color:var(--ink)}.brand span{font-weight:400;color:var(--muted)}.rail-note{font-size:13px;line-height:1.6;margin:var(--s5) 0 var(--s7);color:var(--muted)}nav{display:flex;flex-direction:column;gap:var(--s2)}nav a{font-size:14px;min-height:44px;display:flex;align-items:center;text-decoration:none;color:var(--body)}nav a.active{color:var(--accent);font-weight:700}.rail-bottom{margin-top:auto;display:flex;flex-direction:column;gap:var(--s2)}.rail-bottom button{font-size:12px;display:flex;align-items:center;justify-content:space-between;line-height:1.2}.rail-bottom p{font-size:11px;color:var(--muted);line-height:1.7}kbd{font:11px var(--font-mono);color:var(--muted)}main{margin-left:208px;padding:0 var(--s7);max-width:1488px}section{padding:var(--s8) 0;border-bottom:1px solid var(--rule);scroll-margin-top:var(--s5)}.overview{padding-top:var(--s7);padding-bottom:var(--s7)}.hero{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:0 var(--s7);padding-bottom:var(--s7)}.hero>.eyebrow{grid-column:1/-1}.hero-side{align-self:end;padding-bottom:var(--s1)}.hero-side p{font-size:15px}.hero-side .small{font-size:12px;margin-top:var(--s4)}.button{display:inline-flex;align-items:center;padding:var(--s2) var(--s4);border:1px solid var(--rule);border-radius:6px;text-decoration:none;font-size:14px}.primary{background:var(--accent);color:var(--accent-ink)!important;border-color:var(--accent);margin-top:var(--s3)}.map-toolbar{display:flex;align-items:center;justify-content:space-between;line-height:1.2;border-top:1px solid var(--rule);padding-top:var(--s5);font-size:13px;gap:var(--s4)}.map-toolbar a{white-space:nowrap}.system-map{width:100%;height:auto;margin-top:var(--s4);color:var(--muted)}.wires path{stroke:var(--muted);stroke-width:1.3;fill:none}.node{cursor:pointer;outline:none}.node rect{fill:var(--node);stroke:var(--rule);stroke-width:1.4}.node.selected rect{stroke:var(--accent);fill:var(--selected)}.node:hover rect,.node:focus-visible rect{stroke:var(--accent);stroke-width:2.5}.node text{pointer-events:none}.n-num{font-size:14px;fill:var(--muted);font-family:var(--font-mono)}.n-title{font-size:21px;font-weight:600;fill:var(--ink)}.n-sub{font-size:16px;fill:var(--body)}.n-note{font-size:14px;fill:var(--muted)}.map-caption{font-size:14px;fill:var(--muted)}.node-detail{display:grid;grid-template-columns:minmax(0,.65fr) minmax(0,1fr);gap:var(--s5);padding:var(--s5) 0;border-top:1px solid var(--rule);min-height:150px}.node-detail h3{font-size:20px;margin:0}.node-detail p{font-size:14px;margin:0}.node-detail .sources{grid-column:2;margin-top:calc(-1 * var(--s3))}.sources{font-size:12px;color:var(--muted);line-height:1.9;overflow-wrap:anywhere}.source{font-family:var(--font-mono);font-size:.9em}.scope-line{display:grid;grid-template-columns:100px minmax(0,1fr);gap:var(--s5);border-top:1px solid var(--rule);padding-top:var(--s5);font-size:13px}.scope-line p{margin:0}.mobile-flow{display:none}.lead{font-size:18px;max-width:64ch}.spec-table{max-width:100%;overflow-x:auto;margin:var(--s6) 0}table{width:100%;border-collapse:collapse;font-size:14px;min-width:600px}th,td{border-bottom:1px solid var(--rule);padding:var(--s4);vertical-align:top;text-align:left}th{color:var(--ink);font-weight:600}thead th{font-size:12px;color:var(--muted);background:var(--surface)}code{font-family:var(--font-mono);font-size:.88em;overflow-wrap:anywhere}.formula{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:var(--s5);font:15px/2 var(--font-mono);margin:var(--s5) 0;overflow-x:auto}.notice{border:1px solid var(--rule);padding:var(--s5);border-radius:6px;margin:var(--s6) 0;background:var(--surface);font-size:14px}.notice b{color:var(--ink)}.notice p{margin-bottom:0}.quality-split{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--s7)}.quality-split h3{margin-top:var(--s5)}details{border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:var(--s6) 0}summary{padding:var(--s5) var(--s2);cursor:pointer;font-weight:600;color:var(--ink);min-height:64px}summary:hover{color:var(--accent)}.detail-body{padding:0 var(--s2) var(--s6);overflow-wrap:anywhere;min-width:0}.detail-body h1{font-size:26px}.detail-body h2{font-size:24px;margin-top:var(--s7)}.detail-body h3{font-size:20px}.detail-body table{display:block;overflow-x:auto;min-width:0;max-width:100%}.detail-body pre{max-height:560px}.detail-body ul,.detail-body ol{padding-left:var(--s5)}.protocol{display:flex;align-items:center;flex-wrap:wrap;gap:var(--s3);margin:var(--s6) 0;font-size:13px}.protocol span{padding:var(--s2) var(--s3);border:1px solid var(--rule);border-radius:6px}.protocol b{font-weight:400;color:var(--muted)}.tabs{display:flex;align-items:center;border-bottom:1px solid var(--rule);gap:var(--s2);padding-bottom:var(--s3)}.tabs button[aria-selected=true]{background:var(--ink);color:var(--paper);border-color:var(--ink)}.sample-panel{padding-top:var(--s2)}.sample-panel h3{margin-top:var(--s5)}pre{background:var(--graphite);color:var(--code-ink);padding:var(--s5);border-radius:6px;overflow:auto;line-height:1.65;font-size:13px;max-height:500px;tab-size:2}pre code{overflow-wrap:normal;font-size:inherit;white-space:pre}.image-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--s5)}figure{margin:0;min-width:0}figure:first-child{grid-row:span 2}figure img{display:block;width:100%;height:auto}.image-open{border:1px solid var(--rule);padding:0;border-radius:6px;overflow:hidden;width:100%;line-height:1;display:block;background:var(--surface)}figcaption{font-size:12px;color:var(--muted);padding:var(--s2) 0}.version-row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:var(--s4);padding:var(--s5) 0;border-block:1px solid var(--rule);margin:var(--s5) 0}.version-row code{color:var(--ink)}.version-row p{font-size:13px}.steps{padding-left:var(--s5)}.steps li{padding:var(--s3) 0;max-width:70ch}footer{display:flex;align-items:center;justify-content:space-between;gap:var(--s5);padding:var(--s6) 0;font-size:12px;color:var(--muted)}footer a{white-space:nowrap}.skip{position:fixed;left:var(--s5);top:-80px;z-index:100;background:var(--paper);padding:var(--s4)}.skip:focus{top:var(--s4)}dialog{background:var(--paper);color:var(--body);border:1px solid var(--rule);border-radius:6px;padding:var(--s5);max-width:min(600px,calc(100vw - 32px));width:100%}dialog::backdrop{background:var(--graphite);opacity:.8}.dialog-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:var(--s5)}input{width:100%;height:48px;background:var(--surface);color:var(--ink);border:1px solid var(--rule);border-radius:6px;padding:var(--s3);margin-top:var(--s2)}#search-results{margin-top:var(--s4);display:flex;flex-direction:column}#search-results a{padding:var(--s3);text-decoration:none;min-height:44px}#search-results a.chosen{background:var(--surface)}#image-dialog{max-width:calc(100vw - 48px);width:auto}#large-image{display:block;max-width:100%;max-height:80vh;object-fit:contain}#image-dialog form{text-align:right;margin-bottom:var(--s3)}[hidden]{display:none!important}
@media(max-width:1100px){main{padding-inline:var(--s6)}.hero{gap:var(--s5)}.hero-side p{font-size:14px}.rail{width:188px;padding:var(--s6) var(--s4)}main{margin-left:188px}.n-sub{font-size:15px}}
@media(max-width:900px){.rail{position:relative;width:100%;height:auto;inset:auto;border-right:0;border-bottom:1px solid var(--rule);padding:var(--s4) var(--s5);display:grid;grid-template-columns:minmax(0,1fr) auto;gap:var(--s3)}.rail-note,.rail-bottom p{display:none}.rail nav{grid-column:1/-1;display:flex;flex-direction:row;overflow:auto;gap:var(--s5);order:3}.rail nav a{font-size:13px;min-height:44px;display:flex;align-items:center}.rail-bottom{margin:0;flex-direction:row;align-items:center}.rail-bottom kbd{display:none}.rail-bottom button{font-size:12px;min-height:44px}main{margin-left:0;padding-inline:var(--s5)}.hero{padding-bottom:var(--s6)}section{padding-block:var(--s7)}.overview{padding-top:var(--s6)}.node-detail{min-height:0}.system-map{display:none}.mobile-flow{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--s3);margin:var(--s5) 0}.mobile-flow button{text-align:left;white-space:normal;display:grid;grid-template-columns:24px minmax(0,1fr);gap:var(--s1) var(--s2);padding:var(--s4)}.mobile-flow span{font:13px var(--font-mono);color:var(--muted);align-self:center}.mobile-flow small{grid-column:2;font-size:11px;color:var(--muted)}.mobile-flow b{font-size:15px;color:var(--ink)}.mobile-flow button[aria-pressed=true]{background:var(--selected);border-color:var(--accent)}.quality-split{gap:var(--s5)}.version-row{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:600px){.rail{padding:var(--s3) var(--s4)}main{padding-inline:var(--s4)}.brand{font-size:16px}.rail-bottom button{padding:var(--s2);font-size:11px}.hero{display:block}.hero h1{font-size:clamp(28px,8.5vw,36px);line-height:1.24;margin-bottom:var(--s5)}.rail nav{flex-wrap:wrap;gap:0 var(--s4)}.hero-side p{font-size:14px}.hero>.eyebrow{font-size:9px}.map-toolbar{align-items:flex-start;font-size:12px;gap:var(--s2)}.map-toolbar p{margin:0}.map-toolbar a{font-size:11px;padding-top:var(--s1)}.mobile-flow{grid-template-columns:minmax(0,1fr);gap:var(--s2)}.mobile-flow button{grid-template-columns:24px 100px minmax(0,1fr);padding:var(--s3);align-items:center}.mobile-flow small{grid-column:3;font-size:10px}.node-detail{display:block;padding-block:var(--s4)}.node-detail h3{margin-bottom:var(--s3);font-size:18px}.node-detail .sources{margin-top:var(--s3)}.scope-line{display:block}.scope-line p{margin-top:var(--s2)}h2{font-size:27px}.lead{font-size:16px}.quality-split{display:block}.formula{font-size:12px;padding:var(--s4)}.notice{padding:var(--s4)}.image-grid{grid-template-columns:minmax(0,1fr)}figure:first-child{grid-row:auto}pre{font-size:11px;padding:var(--s4)}.tabs{gap:var(--s2)}.tabs button{font-size:12px;padding:var(--s2) var(--s3)}summary{font-size:14px}.version-row{font-size:13px;gap:var(--s3)}footer{display:block}footer a{display:inline-block;margin-top:var(--s3)}}
@media(prefers-reduced-motion:no-preference){button,a{transition:color .15s,border-color .15s,background-color .15s}}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
'''
script='''const descriptions=NODEDATA;
function selectNode(id){const d=descriptions[id];document.querySelector('#node-detail').innerHTML='<h3>'+d[0]+'</h3><p>'+d[1]+'</p>'+d[2];document.querySelectorAll('[data-node]').forEach(el=>{el.classList.toggle('selected',el.dataset.node===id);el.setAttribute('aria-pressed',String(el.dataset.node===id));});}
document.querySelectorAll('[data-node]').forEach(el=>{el.addEventListener('click',()=>selectNode(el.dataset.node));if(el.tagName.toLowerCase()==='g')el.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectNode(el.dataset.node);}})});selectNode('maps');
const theme=document.querySelector('#theme');theme.onclick=()=>{const dark=document.documentElement.dataset.theme!=='dark';document.documentElement.dataset.theme=dark?'dark':'light';theme.setAttribute('aria-pressed',String(dark));theme.textContent=dark?'切换浅色':'切换深色';};
const tabs=[...document.querySelectorAll('[data-tab]')];function setTab(b){tabs.forEach(t=>{const active=t===b;t.setAttribute('aria-selected',String(active));t.tabIndex=active?0:-1;document.querySelector('#panel-'+t.dataset.tab).hidden=!active;});}tabs.forEach((b,i)=>{b.onclick=()=>setTab(b);b.onkeydown=e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();let n=e.key==='Home'?0:e.key==='End'?tabs.length-1:(i+(e.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;setTab(tabs[n]);tabs[n].focus();}}});
const dialog=document.querySelector('#search-dialog'),input=document.querySelector('#search-input'),results=document.querySelector('#search-results');const entries=[['overview','总体闭环 架构 观测 策略 执行'],['data','地图 点云 NPZ 体素 格式 坐标'],['quality','质量 指标 公式 精度 覆盖 GT F1 Chamfer'],['vlm','VLM 模型 输入 输出 图片 messages 工具 JSON'],['state','全局状态 存储 memory session 版本 恢复']];let chosen=0;function renderSearch(){let q=input.value.trim().toLowerCase();results.innerHTML=entries.filter(x=>x[1].toLowerCase().includes(q)).map(x=>'<a href="#'+x[0]+'">'+x[1]+'</a>').join('')||'<p>未找到，试试“点云”或“VLM”。</p>';chosen=0;markSearch();results.querySelectorAll('a').forEach(a=>a.onclick=()=>dialog.close());}function markSearch(){[...results.querySelectorAll('a')].forEach((a,i)=>a.classList.toggle('chosen',i===chosen));}function openSearch(){dialog.showModal();input.value='';renderSearch();input.focus();}document.querySelector('#search-open').onclick=openSearch;input.oninput=renderSearch;input.onkeydown=e=>{let a=[...results.querySelectorAll('a')];if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();chosen=(chosen+(e.key==='ArrowDown'?1:-1)+a.length)%a.length;markSearch();}if(e.key==='Enter'&&a.length){e.preventDefault();a[chosen].click();}};document.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();dialog.open?dialog.close():openSearch();}});dialog.onclick=e=>{if(e.target===dialog)dialog.close();};
document.querySelector('#large-image').src=document.querySelector('.image-open img').src;const imageDialog=document.querySelector('#image-dialog');document.querySelectorAll('.image-open').forEach(b=>b.onclick=()=>{let image=b.querySelector('img'),large=document.querySelector('#large-image');large.src=image.src;large.alt=image.alt;imageDialog.showModal();});imageDialog.onclick=e=>{if(e.target===imageDialog)imageDialog.close();};const io=new IntersectionObserver(entries=>{for(const e of entries)if(e.isIntersecting)document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+e.target.id));},{rootMargin:'-10% 0px -65% 0px'});document.querySelectorAll('main>section').forEach(s=>io.observe(s));
'''.replace('NODEDATA',json.dumps(node_desc,ensure_ascii=False))
# Inline style and data: the primary page works from a file URL and without a server.
page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark"><title>扫描 Harness · 从数据到决策 | embodied_ai</title><style>'+css+'</style></head><body>'+body+'<script>'+script+'</script></body></html>'
(OUT/'index.html').write_text(page,encoding='utf-8')
(OUT/'tokens.css').write_text(css[:css.index('*{box-sizing')],encoding='utf-8')
source_dir=ROOT/'.archify/architecture-harness-atlas-20261120-135312'
shutil.copy2(source_dir/'architecture.html',OUT/'architecture.html')
for suffix in ['finalize.json','finalize-summary.json','browser-check.json']:
    shutil.copy2(source_dir/'validation-r2'/f'architecture.{suffix}',OUT/f'architecture.{suffix}')
paths={SENSOR_PATH, SNAP_PATH, ATTEMPT/'global_intent.json',ATTEMPT/'response_raw.json',ATTEMPT/'run_meta.json',ATTEMPT/'request_log.json',SESSION/'decisions/int_decision_s000.json',SESSION/'execution_results/exec_step000.json'}
for text_path in (OUT/'evidence').glob('*.md'):
    text=text_path.read_text(encoding='utf-8')
    for target in re.findall(r'\]\(<([^>]+)>\)',text):
        raw=target.partition('#')[0]
        if '://' not in raw:
            p=(text_path.parent/raw).resolve()
            if p.is_file() and p.is_relative_to(ROOT) and p.suffix in {'.py','.md','.yaml','.json','.toml','.npz'}:
                paths.add(p)
    for match in re.finditer(r'(?<![\w])([\w./-]+\.(?:py|md|yaml|json|toml))',text):
        p=ROOT/match[1]
        if p.is_file(): paths.add(p)
for name in ['m2b/platform/isaac_sim.py','m2b/mapping/voxel_map.py','agent_harness/scan_loop_v2.py','agent_harness/vlm_live.py','agent_harness/decisions.py','agent_harness/world/snapshot.py','agent_harness/global_planner/policy.py','agent_harness/prompts/global_reconstruction_v1.md']:
    paths.add(ROOT/name)
for kind in ['rgb','pointcloud_views','completeness_heatmap','candidate_distribution','frontier_distribution']:
    paths.add(ATTEMPT/f'{kind}.png')
manifest={'audited_on':'2026-11-20','repository_identity':None,'reason':'No .git; hashes bind current local bytes, not a fabricated commit.','vlm_input':'Current serializer on recorded snapshot, offline reconstructed; not captured historical HTTP conversation.','files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)]}
(OUT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT/'index.html'),'bytes':len(page.encode()),'sources':len(paths),'snapshot':meta['snapshot_id'],'candidate':decision['action']['candidate_id'],'input_remaining':remaining},ensure_ascii=False))
