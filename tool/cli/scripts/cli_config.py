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

DEFAULT_CONFIG = "config.yaml"
BOARD_TOOLS = ("detect", "calibrate")  # tools that take the shared `board:` section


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


def load_tool_config(path: Optional[str], tool: str) -> Dict[str, Any]:
    """Load the section for ``tool`` (plus ``board:`` for detect/calibrate).

    Without ``path`` the default ``config.yaml`` is used if it exists; an explicit
    path that does not exist is an error.
    """
    if path is None:
        if not os.path.exists(DEFAULT_CONFIG):
            return {}
        path = DEFAULT_CONFIG
    elif not os.path.exists(path):
        raise SystemExit(f"Config file not found: {path}")

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    logging.info(f"⚙️  Config: {path}")

    section = dict(cfg.get(tool) or {})
    if tool in BOARD_TOOLS:
        section = {**(cfg.get("board") or {}), **section}
    return section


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
            except (TypeError, ValueError):
                parser.error(f"{where}.{key}: invalid value {value!r}")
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
