"""Run the ten frozen mac2B/M3 episode-sampling sensitivity fits."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], log: Path, env: dict[str, str], label: str) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", subprocess.list2cmdline(command), flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n$ " + subprocess.list2cmdline(command) + "\n")
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{label}] {line}", end="", flush=True)
            handle.write(line)
        code = process.wait()
    if code:
        raise RuntimeError(f"command failed with exit code {code}: {command[0]}")


def fit_dir(draw_root: Path, smoke: bool) -> Path:
    suffix = "smoke" if smoke else "final"
    return draw_root / "fits" / f"M3_condA_mac2B_{suffix}"


def fit_is_complete(path: Path) -> bool:
    required = (
        "fit.rds",
        "parameter_summary.csv",
        "diagnostic_summary.csv",
        "fit_provenance.json",
        "COMPLETE",
    )
    if not all((path / name).is_file() for name in required):
        return False
    try:
        provenance = json.loads((path / "fit_provenance.json").read_text(encoding="utf-8"))
        expected = provenance["output_sha256"]
        for name in ("fit.rds", "parameter_summary.csv", "diagnostic_summary.csv"):
            if sha256(path / name) != expected[name]:
                return False
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        return False
    return True


def archive_incomplete(path: Path, result_base: Path, draw: int) -> None:
    if not path.exists():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = result_base / "_failed_attempts" / f"draw_{draw}_{path.name}_{stamp}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise RuntimeError(f"failed-attempt archive already exists: {archive}")
    path.rename(archive)
    print(f"ARCHIVED incomplete or invalid result: {path} -> {archive}")


def safe_cleanup_csv(csv_dir: Path, runtime_analysis_root: Path) -> None:
    target = csv_dir.resolve()
    allowed = runtime_analysis_root.resolve()
    if allowed not in target.parents or target.name != "cmdstan_csv":
        raise RuntimeError(f"unsafe CmdStan cleanup target: {target}")
    attempt = target.parent
    if attempt.parent != allowed:
        raise RuntimeError(f"unsafe CmdStan attempt directory: {attempt}")
    if attempt.is_dir():
        shutil.rmtree(attempt)


def prepare_draw(
    package_root: Path,
    draw_root: Path,
    manifest: Path,
    raw: Path,
    config: dict,
    scripts: Path,
    rscript: str,
    env: dict[str, str],
) -> None:
    provenance_path = draw_root / "input_provenance.json"
    data_path = draw_root / "data" / f"formal_osla__{config['arm']}__mac2B.rds"
    manifest_hash = sha256(manifest)
    if provenance_path.is_file() and data_path.is_file():
        prior = json.loads(provenance_path.read_text(encoding="utf-8"))
        if prior.get("manifest_sha256") != manifest_hash:
            raise RuntimeError(f"draw {draw_root.name}: frozen manifest changed after preparation")
        if prior.get("data_sha256") != sha256(data_path):
            raise RuntimeError(f"draw {draw_root.name}: prepared RDS hash mismatch")
        return

    metrics = draw_root / "metrics"
    log = draw_root / "logs" / "prepare.log"
    draw_root.mkdir(parents=True, exist_ok=True)
    run(
        [
            sys.executable,
            str(scripts / "prepare_mac2b_draw.py"),
            "--raw-root",
            str(raw),
            "--manifest",
            str(manifest),
            "--out-dir",
            str(metrics),
            "--arm",
            config["arm"],
        ],
        log,
        env,
        label=f"prepare:{draw_root.name}",
    )
    run(
        [rscript, str(scripts / "build_mac2b_rds.R"), "--root", str(draw_root),
         "--arm", config["arm"]],
        log,
        env,
        label=f"prepare:{draw_root.name}",
    )
    payload = {
        "analysis_id": config["analysis_id"],
        "manifest": str(manifest.resolve()),
        "manifest_sha256": manifest_hash,
        "data": str(data_path.resolve()),
        "data_sha256": sha256(data_path),
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    provenance_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-cmdstan-csv", action="store_true")
    parser.add_argument("--max-concurrent-fits", type=int)
    args = parser.parse_args()

    package_root = args.root.resolve()
    config = json.loads(
        (package_root / "config" / "mac2b_m3_extra10.json").read_text(encoding="utf-8")
    )
    all_draws = [int(x) for x in config["draws"]]
    draws = all_draws[:1] if args.smoke else all_draws
    requested_workers = (
        int(args.max_concurrent_fits)
        if args.max_concurrent_fits is not None
        else int(config["max_concurrent_fits"])
    )
    if requested_workers < 1 or requested_workers > int(config["max_concurrent_fits"]):
        raise SystemExit(f"max-concurrent-fits must be 1..{config['max_concurrent_fits']}")

    chains = 1 if args.smoke else int(config["chains"])
    threads = int(config["threads_per_chain"])
    cores_per_fit = chains * threads
    requested_peak = int(config["chains"]) * threads * int(config["max_concurrent_fits"])
    logical = os.cpu_count() or 4
    safe_by_cpu = max(
        1,
        (max(1, logical - int(config["reserve_logical_cores"]))) // cores_per_fit,
    )
    workers = min(requested_workers, safe_by_cpu, len(draws))
    print(
        f"PARALLEL PLAN jobs={len(draws)} max_concurrent_fits={requested_workers} "
        f"formal_chains=4 threads_per_chain={threads} cores_per_formal_fit=12 "
        f"requested_peak_formal_cores={requested_peak} logical_cores={logical} "
        f"effective_workers={workers}"
    )
    for index, draw in enumerate(draws, start=1):
        print(
            f"{index:02d}/{len(draws):02d} draw={draw} model=M3 group=mac2B "
            f"adapt_delta={config['adapt_delta']:.2f} treedepth={config['max_treedepth']} "
            f"warmup={20 if args.smoke else config['warmup']} "
            f"sampling={20 if args.smoke else config['sampling']} threads_per_chain={threads}"
        )
    if args.dry_run:
        if not args.smoke:
            assert len(draws) == 10 and requested_peak == 48
        print("DRY RUN ONLY: no data, model, or result files were written.")
        return

    rscript = os.environ.get("M31_RSCRIPT", "Rscript.exe")
    env = dict(os.environ)
    rlib = package_root / "environment" / "Rlib"
    cmdstan = package_root / "environment" / "cmdstan" / f"cmdstan-{config['cmdstan_version']}"
    if not rlib.is_dir() or not cmdstan.is_dir():
        raise SystemExit("Package environment is incomplete; run server\\01_setup_environment.ps1")
    env["M31_R_LIB"] = str(rlib.resolve())
    env["CMDSTAN"] = str(cmdstan.resolve())
    env["M31_RUNTIME_ROOT"] = str((package_root / "runtime").resolve())
    env["STAN_NUM_THREADS"] = str(threads)
    scripts = package_root / "fitting_NN" / "scripts"
    raw = package_root / "raw_data" / "frozen_tests" / config["arm"] / config["protocol"]
    manifest_dir = package_root / "manifests" / config["analysis_id"]
    result_base = package_root / "results" / config["results_subdir"]
    mode_root = result_base / "smoke" if args.smoke else result_base
    mode_root.mkdir(parents=True, exist_ok=True)

    for draw in draws:
        draw_root = mode_root / f"draw_{draw}"
        prepare_draw(
            package_root,
            draw_root,
            manifest_dir / f"draw_{draw}.csv",
            raw,
            config,
            scripts,
            rscript,
            env,
        )

    compile_log = mode_root / "logs" / "compile_m3_threaded.log"
    run(
        [rscript, str(scripts / "compile_mac2b_m3_extra10.R"), "--root", str(package_root)],
        compile_log,
        env,
        label="compile:M3",
    )

    pending: list[int] = []
    for draw in draws:
        draw_root = mode_root / f"draw_{draw}"
        target = fit_dir(draw_root, args.smoke)
        if fit_is_complete(target):
            if args.resume:
                if not args.smoke:
                    trajectory = draw_root / "metrics" / "mac2b_m3_posterior_trajectory.csv"
                    parameters = draw_root / "metrics" / "mac2b_m3_group_parameters.csv"
                    if not trajectory.is_file() or not parameters.is_file():
                        recovery_log = draw_root / "logs" / "resume_recovery.log"
                        run(
                            [rscript, str(scripts / "extract_mac2b_posterior_trajectory.R"),
                             "--root", str(draw_root)],
                            recovery_log,
                            env,
                            label=f"{draw}:resume-trajectory",
                        )
                    (draw_root / "DRAW_COMPLETE").write_text("verified\n", encoding="ascii")
                print(f"SKIP integrity-verified complete fit: draw={draw}")
                continue
            raise SystemExit(f"complete fit already exists; use --resume: {target}")
        if target.exists():
            archive_incomplete(target, result_base, draw)
        pending.append(draw)

    runtime_analysis_root = package_root / "runtime" / config["runtime_subdir"]

    def fit_one(draw: int) -> str:
        draw_root = mode_root / f"draw_{draw}"
        target = fit_dir(draw_root, args.smoke)
        manifest = manifest_dir / f"draw_{draw}.csv"
        fit_log = draw_root / "logs" / f"fit_M3_mac2B_{'smoke' if args.smoke else 'formal'}.log"
        expected_draws = 20 if args.smoke else int(config["chains"]) * int(config["sampling"])
        started = time.time()
        command = [
            rscript,
            str(scripts / "fit_mac2b_m3_extra10.R"),
            "--package-root",
            str(package_root),
            "--draw-root",
            str(draw_root),
            "--draw",
            str(draw),
            "--mode",
            "smoke" if args.smoke else "formal",
        ]
        run(command, fit_log, env, label=f"{draw}:M3:mac2B")
        run(
            [rscript, str(scripts / "verify_extra10_fit.R"), str(target / "fit.rds"),
             str(expected_draws)],
            fit_log,
            env,
            label=f"{draw}:verify",
        )
        provenance_path = target / "fit_provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance.update(
            {
                "manifest_sha256": sha256(manifest),
                "data_sha256": sha256(
                    draw_root / "data" / f"formal_osla__{config['arm']}__mac2B.rds"
                ),
                "elapsed_pipeline_seconds": round(time.time() - started, 3),
                "output_sha256": {
                    name: sha256(target / name)
                    for name in ("fit.rds", "parameter_summary.csv", "diagnostic_summary.csv")
                },
            }
        )
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        if not args.keep_cmdstan_csv:
            safe_cleanup_csv(Path(provenance["cmdstan_csv_dir"]), runtime_analysis_root)
            run(
                [rscript, str(scripts / "verify_extra10_fit.R"), str(target / "fit.rds"),
                 str(expected_draws)],
                fit_log,
                env,
                label=f"{draw}:post-cleanup",
            )
        if not args.smoke:
            run(
                [rscript, str(scripts / "extract_mac2b_posterior_trajectory.R"),
                 "--root", str(draw_root)],
                fit_log,
                env,
                label=f"{draw}:trajectory",
            )
        (target / "COMPLETE").write_text("hash-verified\n", encoding="ascii")
        if not fit_is_complete(target):
            raise RuntimeError(f"completion integrity check failed: {target}")
        if not args.smoke:
            (draw_root / "DRAW_COMPLETE").write_text("verified\n", encoding="ascii")
        return f"draw={draw}"

    failures: list[str] = []
    if pending:
        print(f"START pending={len(pending)} concurrent_fits={min(workers, len(pending))}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(pending))) as executor:
            future_map = {executor.submit(fit_one, draw): draw for draw in pending}
            for future in concurrent.futures.as_completed(future_map):
                draw = future_map[future]
                try:
                    print(f"COMPLETE {future.result()}")
                except Exception as exc:  # continue other frozen draws
                    message = f"draw={draw}: {exc}"
                    failures.append(message)
                    print(f"FAILED {message}", file=sys.stderr, flush=True)

    if failures:
        print("Failed fits (successful fits remain resumable):", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        raise SystemExit(1)
    print("SMOKE COMPLETE" if args.smoke else "ALL TEN FORMAL FITS COMPLETE")


if __name__ == "__main__":
    main()
