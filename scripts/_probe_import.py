import pathlib, sys
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
print("sys.path[0:2] =", sys.path[:2])
try:
    import scripts.run_m4_2_live_scan as m
    print("imported ok:", bool(m.code_manifest), bool(m.artifacts_manifest))
except Exception as exc:
    print("IMPORT FAILED:", type(exc).__name__, exc)
