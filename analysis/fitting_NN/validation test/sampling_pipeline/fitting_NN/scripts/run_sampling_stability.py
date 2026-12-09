"""Run the fixed 3-draw × 4-group × 3-model sampling-stability analysis."""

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
from pathlib import Path


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], log: Path, env: dict[str, str], label: str = "pipeline") -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", subprocess.list2cmdline(command), flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n$ " + subprocess.list2cmdline(command) + "\n")
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", env=env)
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{label}] {line}", end="", flush=True)
            handle.write(line)
        code = process.wait()
    if code:
        raise RuntimeError(f"command failed with exit code {code}: {command[0]}")


def complete_fit(fit_dir: Path) -> bool:
    required = ("fit.rds", "parameter_summary.csv", "diagnostic_summary.csv",
                "fit_provenance.json", "COMPLETE")
    return all((fit_dir / name).is_file() for name in required)


def safe_cleanup_runtime(package_root: Path, draw: int, model: str, group: str) -> None:
    runtime_root = (package_root / "runtime").resolve()
    target = (runtime_root / f"draw_{draw}" / f"{model}_{group}").resolve()
    if runtime_root not in target.parents or target.name != f"{model}_{group}":
        raise RuntimeError(f"unsafe runtime cleanup target: {target}")
    if target.is_dir():
        shutil.rmtree(target)


def selected(values: str | None, allowed: list) -> list:
    if values is None:
        return allowed
    parsed = [int(x) if isinstance(allowed[0], int) else x for x in values.split(",")]
    unknown = set(parsed) - set(allowed)
    if unknown:
        raise SystemExit(f"unknown selections: {sorted(unknown)}")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--draws")
    parser.add_argument("--models")
    parser.add_argument("--groups")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-cmdstan-csv", action="store_true")
    parser.add_argument("--max-concurrent-fits", type=int)
    parser.add_argument("--threads-per-chain", type=int)
    args = parser.parse_args()

    package_root = args.root.resolve()
    config = json.loads((package_root / "config" / "analysis_config.json").read_text(encoding="utf-8"))
    draws = selected(args.draws, config["draws"])
    models = selected(args.models, config["models"])
    groups = selected(args.groups, config["groups"])
    if args.force and not (len(draws) == len(models) == len(groups) == 1):
        raise SystemExit("--force requires exactly one draw, one model, and one group")
    threads_per_chain = (args.threads_per_chain if args.threads_per_chain is not None
                         else int(config["threads_per_chain"]))
    requested_workers = (args.max_concurrent_fits if args.max_concurrent_fits is not None
                         else int(config["max_concurrent_fits"]))
    if threads_per_chain < 1 or requested_workers < 1:
        raise SystemExit("--threads-per-chain and --max-concurrent-fits must be >= 1")

    jobs = []
    for draw in draws:
        for model in models:
            for group in groups:
                adapt = (config["mac2b_m3_adapt_delta"]
                         if model == "M3" and group == "mac2B"
                         else config["default_adapt_delta"])
                jobs.append((draw, model, group, adapt))
    for index, (draw, model, group, adapt) in enumerate(jobs, 1):
        print(f"{index:02d}/{len(jobs):02d} draw={draw} model={model} group={group} "
              f"adapt_delta={adapt:.2f} treedepth={config['max_treedepth']} "
              f"warmup={config['warmup']} sampling={config['sampling']} "
              f"threads_per_chain={threads_per_chain}")
    logical_cores = os.cpu_count() or 4
    reserved_cores = int(config.get("reserve_logical_cores", 2))
    cores_per_fit = int(config["chains"]) * threads_per_chain
    safe_workers_by_cpu = max(1, (max(1, logical_cores - reserved_cores)) // cores_per_fit)
    fit_workers = max(1, min(requested_workers, safe_workers_by_cpu, len(jobs)))
    print(f"PARALLEL PLAN logical_cores={logical_cores} reserved={reserved_cores} "
          f"cores_per_fit={cores_per_fit} requested_workers={requested_workers} "
          f"effective_workers={fit_workers}")
    if args.dry_run:
        if args.draws is None and args.models is None and args.groups is None:
            assert len(jobs) == 36
            assert sum(adapt == 0.99 for _, _, _, adapt in jobs) == 3
        print("DRY RUN ONLY: no files were fitted.")
        return

    rscript = os.environ.get("M31_RSCRIPT", "Rscript.exe")
    env = dict(os.environ)
    rlib = (package_root / "environment" / "Rlib").resolve()
    cmdstan = (package_root / "environment" / "cmdstan" /
               f"cmdstan-{config['cmdstan_version']}").resolve()
    if not rlib.is_dir() or not cmdstan.is_dir():
        raise SystemExit("Package Python/R/CmdStan environment is incomplete; run "
                         "server\\01_setup_environment.ps1 first")
    # Pin package-local dependencies even when this driver is called directly,
    # so a machine-wide CMDSTAN variable cannot select an older installation.
    env["M31_R_LIB"] = str(rlib)
    env["CMDSTAN"] = str(cmdstan)
    env["M31_RUNTIME_ROOT"] = str((package_root / "runtime").resolve())
    scripts = package_root / "fitting_NN" / "scripts"
    raw = package_root / "raw_data" / "frozen_tests" / config["arm"] / config["protocol"]
    run([rscript, str(scripts / "compile_models.R"), "--root", str(package_root),
         "--models", ",".join(models)], package_root / "results" / "compile_models.log", env,
        label="compile")

    failures: list[str] = []

    for draw in draws:
        draw_root = package_root / "results" / f"draw_{draw}"
        metrics = draw_root / "metrics"
        log = draw_root / "logs" / "pipeline.log"
        manifest = package_root / "manifests" / f"draw_{draw}.csv"
        draw_root.mkdir(parents=True, exist_ok=True)
        env["M31_DATA_ROOT"] = str(draw_root)

        prepared = metrics / "resolved_sampling_manifest.csv"
        if not prepared.is_file() or args.force:
            run([sys.executable, str(scripts / "prepare_draw_data.py"),
                 "--raw-root", str(raw), "--manifest", str(manifest),
                 "--out-dir", str(metrics), "--arm", config["arm"]], log, env)
            run([rscript, str(scripts / "build_rds.R"), "--root", str(draw_root),
                 "--arm", config["arm"]], log, env)

        pending = []
        for job_draw, model, group, adapt in [job for job in jobs if job[0] == draw]:
            fit_dir = draw_root / "fits" / f"{model}_condA_{group}_final"
            if complete_fit(fit_dir) and args.resume and not args.force:
                print(f"SKIP complete: draw={draw} {model} {group}")
                continue
            pending.append((job_draw, model, group, adapt))

        def fit_one(job: tuple[int, str, str, float]) -> str:
            job_draw, model, group, adapt = job
            fit_dir = draw_root / "fits" / f"{model}_condA_{group}_final"
            fit_log = draw_root / "logs" / f"fit_{model}_{group}.log"
            label = f"{draw}:{model}:{group}"
            started = time.time()
            command = [rscript, str(scripts / "fit_model.R"), "--root", str(draw_root),
                       "--model", model, "--group", group, "--arm", config["arm"],
                       "--chains", str(config["chains"]), "--warmup", str(config["warmup"]),
                       "--sampling", str(config["sampling"]),
                       "--threads", str(threads_per_chain),
                       "--seed", str(config["stan_seed"]), "--adapt-delta", str(adapt),
                       "--max-treedepth", str(config["max_treedepth"])]
            run(command, fit_log, env, label=label)
            run([rscript, str(scripts / "verify_fit.R"), str(fit_dir / "fit.rds")],
                fit_log, env, label=label)
            provenance_path = fit_dir / "fit_provenance.json"
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            provenance.update({
                "draw": draw, "manifest_sha256": hash_file(manifest),
                "data_sha256": hash_file(draw_root / "data" /
                                           f"formal_osla__{config['arm']}__{group}.rds"),
                "fit_sha256": hash_file(fit_dir / "fit.rds"),
                "elapsed_seconds": round(time.time() - started, 3),
            })
            provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            if not args.keep_cmdstan_csv:
                safe_cleanup_runtime(package_root, job_draw, model, group)
                run([rscript, str(scripts / "verify_fit.R"), str(fit_dir / "fit.rds")],
                    fit_log, env, label=label)
            (fit_dir / "COMPLETE").write_text("verified\n", encoding="ascii")
            return label

        if pending:
            draw_workers = min(fit_workers, len(pending))
            print(f"START draw={draw} pending={len(pending)} concurrent_fits={draw_workers}")
            with concurrent.futures.ThreadPoolExecutor(max_workers=draw_workers) as executor:
                future_map = {executor.submit(fit_one, job): job for job in pending}
                for future in concurrent.futures.as_completed(future_map):
                    job_draw, model, group, _ = future_map[future]
                    try:
                        print(f"COMPLETE {future.result()}")
                    except Exception as exc:
                        message = f"draw={job_draw} model={model} group={group}: {exc}"
                        failures.append(message)
                        print(f"FAILED {message}", file=sys.stderr, flush=True)

        expected = [draw_root / "fits" / f"{model}_condA_{group}_final"
                    for model in config["models"] for group in config["groups"]]
        if all(complete_fit(path) for path in expected):
            run([rscript, str(scripts / "compare_models.R"), "--root", str(draw_root)], log, env)
            run([rscript, str(scripts / "extract_mac2b_posterior_trajectory.R"),
                 "--root", str(draw_root)], log, env)
            run([sys.executable, str(scripts / "plot_draw_results.py"),
                 "--root", str(draw_root)], log, env)
            (draw_root / "DRAW_COMPLETE").write_text("verified\n", encoding="ascii")
        else:
            print(f"draw {draw} is partial; downstream comparison deferred")

    all_draws = [package_root / "results" / f"draw_{draw}" / "DRAW_COMPLETE"
                 for draw in config["draws"]]
    if all(path.is_file() for path in all_draws):
        run([sys.executable, str(scripts / "summarize_stability.py"),
             "--root", str(package_root)], package_root / "results" / "summary.log", env)
    else:
        print("Not all three draws are complete; cross-draw summary deferred.")
    if failures:
        print("\nFailed fits (completed fits remain resumable):", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

