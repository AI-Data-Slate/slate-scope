"""``slate-scope`` command line: plugin discovery, shared flags, output and exit codes."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slate_scope.schema import SCHEMA_VERSION, ScopeInputError

SUBCOMMAND_MODULES = ("toy", "weights", "lens", "obs", "report")
_INPUT_ERRORS = (ScopeInputError, FileNotFoundError, ValueError, TimeoutError, OSError)
_MAX_SUMMARY_LINES = 24


class _ScopeParser(argparse.ArgumentParser):
    """Adds the shared ``--json`` / ``--out`` flags to every parser that gets a handler."""

    def set_defaults(self, **kwargs: Any) -> None:
        super().set_defaults(**kwargs)
        if "handler" in kwargs:
            try:
                self.add_argument("--json", action="store_true", help="print machine-readable JSON")
            except argparse.ArgumentError:
                pass  # the subcommand already declared it
            try:
                self.add_argument("--out", type=Path, default=None, help="also write JSON here")
            except argparse.ArgumentError:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = _ScopeParser(prog="slate-scope", description="Inspect small transformers on CPU.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name in SUBCOMMAND_MODULES:
        if importlib.util.find_spec(f"slate_scope.{name}") is None:
            continue
        module = importlib.import_module(f"slate_scope.{name}")
        module.register_cli(sub)
    return parser


def _human_summary(command: str, payload: dict[str, Any], out: Path | None) -> str:
    lines = [command]
    for key, value in payload.items():
        if key == "schema_version":
            continue
        if value is None or isinstance(value, (bool, int, float)):
            lines.append(f"  {key}: {value}")
        elif isinstance(value, str) and len(value) <= 200:
            lines.append(f"  {key}: {value}")
        elif isinstance(value, (list, dict)):
            lines.append(f"  {key}: {len(value)} item(s)")  # pyright: ignore[reportUnknownArgumentType]
        if len(lines) >= _MAX_SUMMARY_LINES:
            lines.append("  ...")
            break
    if out is not None:
        lines.append(f"  out: {out}")
    return "\n".join(lines)


def _emit_error(exc: BaseException, as_json: bool) -> None:
    if as_json:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "ok": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(f"error: {exc}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 2)
    as_json = bool(getattr(args, "json", False))
    out: Path | None = getattr(args, "out", None)
    command = str(args.command)
    try:
        payload: dict[str, Any] = args.handler(args)
        text = json.dumps(payload, indent=2, allow_nan=False)
    except _INPUT_ERRORS as exc:
        _emit_error(exc, as_json)
        return 2
    except Exception as exc:
        print(f"unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    try:
        if command == "report":
            print(text if as_json else f"Wrote report to {payload.get('out')}")
            return 0
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        if as_json:
            print(text)
        else:
            print(_human_summary(command, payload, out))
    except _INPUT_ERRORS as exc:
        _emit_error(exc, as_json)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
