import os
import re
from pathlib import Path

import yaml

# Resolve the project root from this file's location so that globals can be
# loaded regardless of the current working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_GLOBALS_PATH = _PROJECT_ROOT / "globals.yml"

_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}|\$([A-Z_][A-Z0-9_]*)")


def _expand_env(value):
    """Expand ``${VAR}``, ``${VAR:-default}``, and ``$VAR`` within string values."""
    if not isinstance(value, str):
        return value

    def _sub(match: re.Match) -> str:
        braced_name = match.group(1)
        braced_default = match.group(2)
        bare_name = match.group(3)
        name = braced_name if braced_name is not None else bare_name
        if name is None:
            return match.group(0)
        resolved = os.environ.get(name)
        if resolved is not None:
            return resolved
        if braced_default is not None:
            return braced_default
        return match.group(0)

    return _ENV_PATTERN.sub(_sub, value)


def _resolve_path(value: str) -> Path:
    """Return an absolute Path; treat relative values as project-root-relative."""
    expanded = _expand_env(value)
    path = Path(expanded)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path


with open(_GLOBALS_PATH, "r") as stream:
    data = yaml.safe_load(stream)

# Environment variables take highest precedence, then globals.yml. This lets
# users relocate large caches (stats, results) without editing the repo.
RESULTS_DIR = _resolve_path(os.environ.get("MDMKE_RESULTS_DIR", data["RESULTS_DIR"]))
DATA_DIR = _resolve_path(os.environ.get("MDMKE_DATA_DIR", data["DATA_DIR"]))
STATS_DIR = _resolve_path(os.environ.get("MDMKE_STATS_DIR", data["STATS_DIR"]))
HPARAMS_DIR = _resolve_path(os.environ.get("MDMKE_HPARAMS_DIR", data["HPARAMS_DIR"]))
KV_DIR = _resolve_path(os.environ.get("MDMKE_KV_DIR", data["KV_DIR"]))

REMOTE_ROOT_URL = data["REMOTE_ROOT_URL"]
