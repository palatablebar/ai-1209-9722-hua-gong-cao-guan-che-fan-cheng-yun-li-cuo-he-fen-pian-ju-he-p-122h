"""Command-line interface for tanker_backhaul diagnostics, benchmarks, and serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from tanker_backhaul.coordinator import TankerBackhaulCoordinator
from tanker_backhaul.corridor_parity_bench.service import CorridorParityBenchService
from tanker_backhaul.http_api import create_server


def _default_db_path() -> str:
    env_path = os.environ.get("TANKER_DB_PATH")
    if env_path:
        return env_path
    if Path("/data").is_dir():
        return "/data/tanker_ledger.sqlite3"
    return ":memory:"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tanker_backhaul.cli",
        description="Chemical tanker hazmat compatibility and backhaul matching CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end backhaul matching and rollback demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    bench_p = sub.add_parser("bench", help="Run O(N) linear latency and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Total tanker bid slots to process")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Slots per micro-batch step")

    settle_bench_p = sub.add_parser(
        "settle-bench",
        help="Benchmark segmented continuation settlement against the linear baseline",
    )
    settle_bench_p.add_argument("--items", type=int, default=1500, help="Total waybill slots to settle")
    settle_bench_p.add_argument("--segment-size", type=int, default=50, help="Waybills per bid segment")
    settle_bench_p.add_argument("--max-ratio", type=float, default=5.0, help="Max allowed time/memory ratio vs baseline")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run 5-way parity verification and fault-replay suite",
    )

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db-path", default=_default_db_path(), help="SQLite WAL database path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        coord = TankerBackhaulCoordinator(db_path=args.db_path)
        try:
            summary = coord.run_demo()
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        finally:
            coord.close()
        return 0

    if args.command == "bench":
        bench = CorridorParityBenchService()
        report = bench.run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0

    if args.command == "settle-bench":
        bench = CorridorParityBenchService()
        report = bench.run_segment_settlement_bench(
            items=args.items, segment_size=args.segment_size, max_allowed_ratio=args.max_ratio
        )
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.within_limits else 1

    if args.command in {"fault-replay", "fuzz"}:
        bench = CorridorParityBenchService()
        summary = bench.run_fault_replay()
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
        return 0 if summary.all_passed else 1

    if args.command == "serve":
        coord = TankerBackhaulCoordinator(db_path=args.db_path)
        server = create_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
