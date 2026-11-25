import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class ProjectConfig:
    config_path: Path
    paths: dict[str, Path]
    outputs_dir: Path
    reproduction: dict[str, Any]


def load_config(path: str | Path) -> ProjectConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    env_file_value = raw.get("env_file")
    if env_file_value:
        env_file = _resolve_path(config_path.parent, str(env_file_value))
        load_dotenv(env_file, override=False)

    configured_paths = raw.get("paths", {})
    paths = {
        key: _resolve_path(config_path.parent, _expand_environment(value))
        for key, value in configured_paths.items()
        if value
    }
    outputs = raw.get("outputs", {}).get("directory", "outputs")
    outputs_dir = _resolve_path(config_path.parent, str(outputs))
    return ProjectConfig(
        config_path=config_path,
        paths=paths,
        outputs_dir=outputs_dir,
        reproduction=raw.get("reproduction", {}),
    )


def _expand_environment(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.environ.get(name)
        if not resolved:
            raise RuntimeError(f"Configuration requires environment variable {name}.")
        return resolved

    return _ENV_REFERENCE.sub(replace, value)


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()
