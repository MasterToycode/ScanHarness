"""Launch only a NEW real-API M5 GUI episode and its live Open3D viewer.

No mock policy, recorded clouds, replay path, or old map is loaded here.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\isaac\sim62\Scripts\python.exe")
DEMO_ROOT = ROOT / "runs" / "m5_demo"
CURRENT = DEMO_ROOT / "current_live.json"
MODE = "LIVE_REAL_API"


def scan_command(run_dir: Path) -> list[str]:
    relative = run_dir.relative_to(ROOT)
    return [
        str(PYTHON), "-u", str(ROOT / "scripts/run_m4_2_live_scan.py"),
        "--gui", "--policy", "generic_c2f", "--no-tools", "--images", "--thinking", "off",
        "--max-steps", "0", "--wall-clock-budget-s", "2400",
        "--generic-spatial", "--generic-cell-m", "0.10",
        "--generic-max-cells", "6", "--generic-direction-count", "12",
        "--completion-gate-mode", "shadow",
        "--completion-gate-config", str(ROOT / "configs/completion_gate_calibrated.json"),
        "--coarse-completion-mode", "shadow", "--completion-v2-mode", "enforce",
        "--completion-v2-config", str(ROOT / "configs/completion_gate_v2_saturated.json"),
        "--max-attitude-drift-deg", "10", "--max-yaw-drift-deg", "20",
        "--episode-root", str(run_dir / "episodes"),
        "--session-root", str(relative / "sessions"),
        "--memory-root", str(relative / "memory"),
        "--live-cloud-dir", str(run_dir / "live_cloud"), "--save-step-clouds",
        "--label", "demo_real_vlm",
    ]


def viewer_command(directory: Path) -> list[str]:
    return [str(PYTHON), "-u", str(ROOT / "scripts/live_cloud_viewer.py"),
            "--dir", str(directory), "--point-size", "4", "--poll-interval", "0.1"]


def new_run() -> Path:
    DEMO_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"real_api_{datetime.now():%Y%m%d_%H%M%S}_", dir=DEMO_ROOT))
    (run_dir / "live_cloud").mkdir()
    payload = {"mode": MODE, "run_dir": str(run_dir),
               "live_cloud_dir": str(run_dir / "live_cloud")}
    if CURRENT.exists():
        json.loads(CURRENT.read_text(encoding="utf-8"))
    temporary = CURRENT.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, CURRENT)
    return run_dir


def existing_isaac_pids(run_dir: Path | None = None) -> list[int]:
    if os.name != "nt":
        return []
    query = (
        "@(Get-CimInstance Win32_Process | Where-Object { "
        "$_.Name -match '^(python|pythonw|kit|isaac-sim)\\.exe$' -and "
        "($_.Name -match '^(kit|isaac-sim)\\.exe$' -or "
        "$_.CommandLine -match 'run_m4_2_live_scan\\.py(?=\\s|\"|$)|run_m2b[^ ]*\\.py(?=\\s|\"|$)|isaacsim[\\\\/]') "
        "} | ForEach-Object { $_.ProcessId }) | ConvertTo-Json -Compress"
    )
    if run_dir is not None:
        escaped = str(run_dir).replace("'", "''")
        query = query.replace("} | ForEach-Object", "} | Where-Object { $_.CommandLine -match [regex]::Escape('" + escaped + "') } | ForEach-Object")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", query],
                            capture_output=True, text=True, check=True)
    value = json.loads(result.stdout) if result.stdout.strip() else []
    return [value] if isinstance(value, int) else value


def start_viewer(directory: Path) -> subprocess.Popen:
    """Wait for the empty viewer to be ready BEFORE starting the first capture."""
    flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
    log = directory.parent / f"open3d_{datetime.now():%H%M%S_%f}.log"
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(viewer_command(directory), cwd=ROOT, creationflags=flags,
                                   stdout=handle, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 30
    while process.poll() is None:
        text = log.read_text(encoding="utf-8", errors="replace")
        if "[viewer] waiting for" in text:
            print(f"Open3D已就绪，当前点云为空。日志: {log}", flush=True)
            return process
        if time.monotonic() >= deadline:
            process.terminate()
            process.wait(timeout=5)
            raise TimeoutError(f"Open3D尚未就绪，未启动Isaac/API。查看: {log}")
        time.sleep(0.1)
    raise RuntimeError(f"Open3D提前退出，未启动Isaac/API。查看: {log}")


def verify_finished_run(run_dir: Path) -> int:
    paths = list((run_dir / "episodes").glob("*/m4_2_loop.json"))
    if len(paths) != 1:
        print("[未验收] 没有找到本次完整报告；请查看扫描控制台。")
        return 2
    report = json.loads(paths[0].read_text(encoding="utf-8"))
    code = (report.get("termination") or {}).get("code")
    calls = int((report.get("vlm") or {}).get("calls", 0))
    initial = paths[0].parent / "clouds" / "initial.npz"
    reports = (report.get("completion_v2_gate") or {}).get("reports") or []
    v2_complete = bool(reports and reports[-1].get("status") == "COMPLETE" and reports[-1].get("allowed"))
    viewer_received_initial = any(
        any("[viewer-rendered] frame=1 " in line and "INITIAL_CAPTURE" in line for line in log.read_text(encoding="utf-8", errors="replace").splitlines())
        for log in run_dir.glob("open3d_*.log")
    )
    passed = code == "STOP_COMPLETE" and v2_complete and calls > 0 and initial.is_file() and viewer_received_initial
    summary = {"accepted_complete": passed, "termination": code, "v2_gate_complete": v2_complete,
               "successful_vlm_decisions": calls, "viewer_rendered_initial": viewer_received_initial,
               "initial_capture_saved": initial.is_file(), "report": str(paths[0])}
    (run_dir / "demo_acceptance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"终止: {code} | VLM成功决策: {calls}次（不含失败/重试） | 首帧保存: {initial.is_file()} | 首帧渲染回执: {viewer_received_initial}")
    print("完整自主扫描通过。" if passed else "本轮未通过完整展示验收：预算/失败/人工中止不算完成。")
    return 0 if passed else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scan", "viewer"))
    parser.add_argument("--check", action="store_true", help="print and validate only; no launches or API")
    args = parser.parse_args(argv)
    for path in (PYTHON, ROOT / "scripts/run_m4_2_live_scan.py", ROOT / "scripts/live_cloud_viewer.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.check:
        from run_m4_2_live_scan import _build_parser, _harness_config
        sample = DEMO_ROOT / "CHECK_ONLY"
        command = scan_command(sample)
        _harness_config(_build_parser().parse_args(command[3:]))
        print("[CHECK ONLY] 全新真实API管线；未启动Isaac、API或查看器。")
        print(subprocess.list2cmdline(command))
        print(subprocess.list2cmdline(viewer_command(sample / "live_cloud")))
        return 0
    if args.mode == "viewer":
        if not CURRENT.exists():
            print("请先启动 demo_m5_scan.cmd；不会加载历史点云。")
            return 2
        state = json.loads(CURRENT.read_text(encoding="utf-8"))
        if state.get("mode") != MODE:
            print("当前指针不是新的真实API演示，拒绝加载。请启动 demo_m5_scan.cmd。")
            return 2
        if not existing_isaac_pids(Path(state["run_dir"])):
            print("本次真实扫描进程没有在运行；拒绝把上次保存的点云当实时流打开。请双击 demo_m5_scan.cmd。")
            return 2
        print(f"本次实时数据: {state['live_cloud_dir']}\nR=重置视角，Q/Esc=退出。")
        return subprocess.call(viewer_command(Path(state["live_cloud_dir"])), cwd=ROOT)
    pids = existing_isaac_pids()
    if pids:
        print(f"检测到Isaac/扫描进程 {pids}。先手动关闭旧实例，避免显存冲突。")
        return 2
    print("本次从零开始：首帧采集 → 粗扫 → 真实DeepSeek细扫 → CompletionGateV2判停。")
    print("参考20–40次API、20–40分钟；按2026-11-26官方峰谷价、无缓存估计约0.8–3.2元。")
    print("实际取决于调用量和token；40分钟安全超时不是硬费用上限，也不算完成。")
    if input("确认本次真实API费用，输入 VLM 开始；其他输入取消: ").strip() != "VLM":
        return 0
    run_dir = new_run()
    command = scan_command(run_dir)
    (run_dir / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    print(f"全新结果目录: {run_dir}", flush=True)
    start_viewer(run_dir / "live_cloud")
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1")
    result = subprocess.call(command, cwd=ROOT, env=env)
    print(f"扫描进程退出码: {result}。Open3D保留本轮最终点云；Q退出。\n结果: {run_dir}")
    return result if result else verify_finished_run(run_dir)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("已请求中止；请确认Isaac窗口已关闭。")
        raise SystemExit(130)
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
