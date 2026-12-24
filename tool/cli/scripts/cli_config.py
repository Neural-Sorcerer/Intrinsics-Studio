"""YAML config file for the CLI tools.

Config values become the argparse defaults, so a flag typed on the command line always
overrides the file. Every ``store_true`` flag also gets a ``--no-<flag>`` twin, so a
switch the config turns on can still be turned off from the CLI.
"""
# === Standard Libraries ===
import os
import argparse
import logging
from typing import *

# === Third-Party Libraries ===
import yaml

CONFIG_DIR = "configs"
DEFAULT_CONFIG = os.path.join(CONFIG_DIR, "config.yaml")
SECTIONS = ("camera", "board", "session", "detect", "calibrate", "visualize")


def pop_config_path(argv: List[str]) -> Tuple[Optional[str], List[str]]:
    """Remove ``--config PATH`` / ``--config=PATH`` from argv (anywhere in it).

    Returns:
        ``(path or None, remaining argv)``
    """
    rest, path, i = [], None, 0
    while i < len(argv):
        if argv[i] == "--config" and i + 1 < len(argv):
            path, i = argv[i + 1], i + 2
            continue
        if argv[i].startswith("--config="):
            path = argv[i].split("=", 1)[1]
        else:
            rest.append(argv[i])
        i += 1
    return path, rest


def _read_config(path: str) -> Dict[str, Any]:
    """Read a YAML config, rejecting unknown top-level sections."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    unknown = set(cfg) - set(SECTIONS)
    if unknown:
        raise SystemExit(f"{path}: unknown section(s) {sorted(unknown)}, expected {list(SECTIONS)}")
    logging.info(f"⚙️  Config: {path}")
    return cfg


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``base`` with ``override`` on top, merging nested sections key by key."""
    merged = dict(base)
    for key, value in override.items():
        both_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both_dicts else value
    return merged


def load_tool_config(path: Optional[str], tool: str) -> Dict[str, Any]:
    """Load the values for ``tool``: the default config with ``path`` (if given) on top.

    ``path`` is a file or the name of one in ``configs/`` (``DMS`` == ``configs/DMS.yaml``).
    The shared ``camera:``, ``board:`` and ``session:`` values are handed to every tool that
    uses them; a value in the tool's own section wins.
    """
    cfg = _read_config(DEFAULT_CONFIG) if os.path.exists(DEFAULT_CONFIG) else {}
    if path is not None:
        if not os.path.isfile(path):
            named = os.path.join(CONFIG_DIR, f"{path}.yaml")
            if not os.path.isfile(named):
                available = sorted(f[:-len(".yaml")] for f in os.listdir(CONFIG_DIR) if f.endswith(".yaml"))
                raise SystemExit(f"Config not found: {path}. Available in {CONFIG_DIR}/: {', '.join(available)}")
            path = named
        cfg = _merge(cfg, _read_config(path))

    camera, board = cfg.get("camera") or {}, cfg.get("board") or {}
    section = cfg.get(tool) or {}
    calibrate = cfg.get("calibrate") or {}
    collect = {**camera, **(calibrate.get("collect") or {})}
    session = {"session": cfg.get("session") or collect.get("session_name")}
    if collect.get("output_dir"):
        session["sessions_dir"] = collect["output_dir"]

    if tool == "detect":
        camera = {key: value for key, value in camera.items() if key != "session_name"}
        return {**board, **camera, **session, **section}
    if tool == "calibrate":
        return {
            **board,
            **section,
            "collect": collect,
            "calibrate": {**session, **(section.get("calibrate") or {})},
            "filter": {**session, **(section.get("filter") or {})},
        }
    return {**session, **section}


def apply_config(parser: argparse.ArgumentParser, values: Dict[str, Any], where: str = "config") -> None:
    """Set config values as parser defaults; nested dicts go to the sub-command of that name.

    Keys are the long flag names with ``_`` or ``-`` (``square_length`` == ``square-length``).
    Unknown keys, bad types and values outside ``choices`` are rejected.
    """
    subparsers = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    actions = {}  # first action per dest, so `--no-<flag>` twins don't shadow the original
    for a in parser._actions:
        if a.option_strings:
            actions.setdefault(a.dest, a)

    defaults = {}
    for key, value in values.items():
        if subparsers is not None and key in subparsers.choices:
            apply_config(subparsers.choices[key], value or {}, f"{where}.{key}")
            continue
        action = actions.get(key.replace("-", "_"))
        if action is None or isinstance(action, argparse._HelpAction):
            parser.error(f"{where}: unknown key '{key}'")
        if isinstance(action, argparse._StoreTrueAction):
            if not isinstance(value, bool):
                parser.error(f"{where}.{key}: expected true/false, got {value!r}")
        elif value is not None and action.type is not None:
            try:
                value = action.type(value)
            except (TypeError, ValueError) as error:
                parser.error(f"{where}.{key}: invalid value {value!r} ({error})")
        if action.choices is not None and value not in action.choices:
            parser.error(f"{where}.{key}: {value!r} is not one of {list(action.choices)}")
        defaults[action.dest] = value
    parser.set_defaults(**defaults)


def add_negative_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--no-<flag>`` for every ``store_true`` flag of the parser and its sub-commands."""
    for action in list(parser._actions):
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                add_negative_flags(sub)
        elif isinstance(action, argparse._StoreTrueAction):
            flag = next(s for s in action.option_strings if s.startswith("--"))
            parser.add_argument(f"--no-{flag[2:]}", dest=action.dest, action="store_false", help=argparse.SUPPRESS)


def configure(parser: argparse.ArgumentParser, config: Optional[Dict[str, Any]], tool: str) -> None:
    """Apply a tool's config section (``tool`` labels error messages) and add ``--no-<flag>`` switches."""
    add_negative_flags(parser)
    if config:
        apply_config(parser, config, tool)
