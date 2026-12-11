"""Launch the Campus Helpdesk agents on ports 8000, 8001, and 8002."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVICES = [
    ("Policy Specialist", "specialist_a2a_server.py", 8001),
    ("Grounding Critic", "critic_agent.py", 8002),
    ("Orchestrator", "main_orchestrator.py", 8000),
]


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Rebuild the FAISS index before starting the agents",
    )
    args = parser.parse_args()

    if args.reindex:
        result = subprocess.run(
            [sys.executable, "rag_engine.py", "--reindex"],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            return result.returncode

    processes: list[subprocess.Popen] = []
    try:
        for name, script, port in SERVICES:
            print(f"Starting {name} on port {port}...")
            processes.append(
                subprocess.Popen(
                    [sys.executable, script],
                    cwd=ROOT,
                )
            )
        print("Agents running. Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
            for process in processes:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Agent process exited with code {process.returncode}"
                    )
    except (KeyboardInterrupt, RuntimeError) as exc:
        if isinstance(exc, RuntimeError):
            print(exc, file=sys.stderr)
        return 1 if isinstance(exc, RuntimeError) else 0
    finally:
        for process in processes:
            stop(process)


if __name__ == "__main__":
    raise SystemExit(main())
