"""
Region 5 Cochlear Experiment — Auto-runner.
Runs: extraction → evaluation → summary report.
Designed for unattended overnight execution.
"""
import subprocess, sys, time, json
from pathlib import Path
from datetime import datetime

WS = Path("d:/RAILWAY/workspace/region5")
LOG_DIR = WS / "experiments/logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
MASTER_LOG = LOG_DIR / f"master_{TIMESTAMP}.log"

def log(msg):
    entry = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(entry, flush=True)
    with open(MASTER_LOG, 'a', encoding='utf-8') as f:
        f.write(entry + '\n')

def run_step(name, script, timeout_s=28800):
    """Run a Python script and return success/failure."""
    log(f"{'='*60}")
    log(f"STEP: {name}")
    log(f"Script: {script}")
    log(f"{'='*60}")

    step_log = LOG_DIR / f"{name}_{TIMESTAMP}.log"
    t0 = time.time()

    try:
        result = subprocess.run(
            [sys.executable, '-u', str(script)],
            cwd=str(WS),
            stdout=open(step_log, 'w', encoding='utf-8'),
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            log(f"✓ {name} COMPLETED in {elapsed/60:.1f} min (exit={result.returncode})")
            return True, elapsed
        else:
            log(f"✗ {name} FAILED in {elapsed/60:.1f} min (exit={result.returncode})")
            log(f"  Check log: {step_log}")
            return False, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        log(f"✗ {name} TIMEOUT after {elapsed/60:.1f} min (limit: {timeout_s/3600:.1f}h)")
        return False, elapsed
    except Exception as e:
        elapsed = time.time() - t0
        log(f"✗ {name} ERROR: {e}")
        return False, elapsed

def write_summary(results, log_path):
    """Write experiment summary report."""
    lines = []
    lines.append("=" * 70)
    lines.append("REGION 5 COCHLEAR EXPERIMENT — SUMMARY REPORT")
    lines.append(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 70)
    lines.append("")

    for step_name, (success, elapsed) in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        lines.append(f"  {step_name}: {status} ({elapsed/60:.1f} min)")

    lines.append("")
    lines.append("Output files:")
    for f in sorted(WS.glob("data_processed/features_region5_cochlear_v3*")):
        size_mb = f.stat().st_size / 1e6
        lines.append(f"  {f.name} ({size_mb:.1f} MB)")
    for f in sorted((WS / "experiments/results").glob("cochlear_*")):
        lines.append(f"  experiments/results/{f.name}")

    lines.append("")
    lines.append("Log files:")
    for f in sorted(LOG_DIR.glob(f"*{TIMESTAMP}*")):
        lines.append(f"  experiments/logs/{f.name}")

    lines.append("")
    lines.append("=" * 70)

    report = '\n'.join(lines)
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(report)
    log(report)

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    log("REGION 5 COCHLEAR EXPERIMENT — AUTO-RUNNER")
    log(f"Master log: {MASTER_LOG}")
    log(f"Python: {sys.executable}")
    log("")

    results = {}

    # ── Step 1: Extract cochlear features ──
    success, elapsed = run_step(
        "01_extract_cochlear",
        WS / "src/extract_cochlear_v3.py",
        timeout_s=21600,  # 6 hours max
    )
    results['extraction'] = (success, elapsed)

    if not success:
        log("EXTRACTION FAILED — stopping pipeline")
        write_summary(results, LOG_DIR / f"summary_{TIMESTAMP}.txt")
        sys.exit(1)

    # Verify output exists
    out_file = WS / "data_processed/features_region5_cochlear_v3.parquet"
    if not out_file.exists():
        log(f"ERROR: Output file not found: {out_file}")
        results['extraction'] = (False, elapsed)
        write_summary(results, LOG_DIR / f"summary_{TIMESTAMP}.txt")
        sys.exit(1)

    size_mb = out_file.stat().st_size / 1e6
    log(f"Extraction output: {out_file.name} ({size_mb:.1f} MB)")

    # ── Step 2: Evaluate all variants ──
    success2, elapsed2 = run_step(
        "02_eval_cochlear",
        WS / "src/eval_cochlear_all.py",
        timeout_s=14400,  # 4 hours max
    )
    results['evaluation'] = (success2, elapsed2)

    # ── Write summary ──
    write_summary(results, LOG_DIR / f"summary_{TIMESTAMP}.txt")

    if all(s for s, _ in results.values()):
        log("ALL STEPS COMPLETED SUCCESSFULLY ✓")
    else:
        log("SOME STEPS FAILED — check logs")
