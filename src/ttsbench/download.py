"""Download the weights for every installed model, plus the ASR models the benchmark uses.

Files land in the Hugging Face cache and models/ (Kokoro, NeMo VITS if not already in the NeMo cache, and unpacked NeMo archives).
Runs that find a file already present skip it.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import time

from ttsbench.core import ASR_REQUIRES, installed
from ttsbench.registry import MODELS


def _run_task(label: str, action) -> tuple[str, float, Exception | None]:
    start = time.perf_counter()
    try:
        action()
    except Exception as error:
        return label, time.perf_counter() - start, error
    return label, time.perf_counter() - start, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        help="default: every installed model",
    )
    parser.add_argument(
        "--skip-asr",
        action="store_true",
        help="skip the ASR models used by the benchmark",
    )
    args = parser.parse_args()

    tasks = []
    for spec in (MODELS[model_id] for model_id in args.models or MODELS):
        if not spec.available:
            print(f"skip {spec.id}: not installed, run `{spec.install_command}`")
            continue
        if spec.online:
            print(f"skip {spec.id}: cloud service, nothing to download")
            continue
        tasks.append((f"{spec.id} ({len(spec.voices)} voices)", spec.id, spec.download))

    if not args.skip_asr and installed(*ASR_REQUIRES):
        from ttsbench.asr import ASR_MODELS, download_asr

        for language, (repo, _) in ASR_MODELS.items():
            tasks.append(
                (f"ASR {repo}", f"asr-{language}", lambda lang=language: download_asr(lang))
            )

    failures = []
    if tasks:
        with ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as pool:
            futures = {
                pool.submit(_run_task, label, action): key
                for label, key, action in tasks
            }
            for future in as_completed(futures):
                label, elapsed, error = future.result()
                if error is not None:
                    failures.append(futures[future])
                    print(f"failed {label}: {error}", file=sys.stderr)
                else:
                    print(f"ready {label} in {elapsed:.1f}s", flush=True)

    if failures:
        sys.exit(f"failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
