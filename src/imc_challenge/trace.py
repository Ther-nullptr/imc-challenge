from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass
class RunTrace:
    run_dir: Path
    config: dict[str, Any]
    metric_fields: list[str] = field(default_factory=list)

    @classmethod
    def create(
        cls, base_dir: str | Path, experiment_name: str, config: dict[str, Any]
    ) -> "RunTrace":
        base = Path(base_dir)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        config_blob = json.dumps(config, sort_keys=True, default=_json_default).encode(
            "utf-8"
        )
        suffix = hashlib.sha1(config_blob).hexdigest()[:8]
        run_dir = base / f"{timestamp}-{experiment_name}-{suffix}"
        run_dir.mkdir(parents=True, exist_ok=False)
        trace = cls(run_dir=run_dir, config=config)
        trace.write_json("config.json", config)
        return trace

    def write_json(self, name: str, payload: dict[str, Any]) -> None:
        (self.run_dir / name).write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
                default=_json_default,
            ),
            encoding="utf-8",
        )

    def write_dataset_manifest(
        self,
        name: str,
        root: str | Path,
        samples: list[dict[str, Any]],
        total_samples: int | None = None,
    ) -> None:
        manifest_samples: list[dict[str, Any]] = []
        for sample in samples:
            item = dict(sample)
            path = Path(item["path"])
            if path.exists() and path.is_file():
                item["sha256"] = sha256_file(path)
                item["bytes"] = path.stat().st_size
            manifest_samples.append(item)
        self.write_json(
            "dataset_manifest.json",
            {
                "name": name,
                "root": str(root),
                "num_samples": len(samples) if total_samples is None else total_samples,
                "manifested_samples": len(samples),
                "samples": manifest_samples,
            },
        )

    def append_metric(self, metric: dict[str, Any]) -> None:
        metrics_path = self.run_dir / "metrics.csv"
        if not self.metric_fields:
            self.metric_fields = list(metric.keys())
            with metrics_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.metric_fields)
                writer.writeheader()
                writer.writerow(metric)
            return
        row = {key: metric.get(key, "") for key in self.metric_fields}
        with metrics_path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=self.metric_fields).writerow(row)

    def write_csv(self, name: str, rows: list[dict[str, Any]]) -> None:
        path = self.run_dir / name
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = list(rows[0])
        for row in rows[1:]:
            fields.extend(key for key in row if key not in fields)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {field: row.get(field, "") for field in fields} for row in rows
            )

    def finalize(self, required_artifacts: Iterable[str] = ()) -> None:
        missing = sorted(
            name for name in required_artifacts if not (self.run_dir / name).is_file()
        )
        if missing:
            raise FileNotFoundError(
                "Missing required run artifacts: " + ", ".join(missing)
            )
        env: dict[str, Any] = {
            "python": sys.version,
            "platform": platform.platform(),
            "cwd": os.getcwd(),
            "argv": sys.argv,
        }
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=env["cwd"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=env["cwd"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            env["git_commit"] = commit
            env["git_dirty"] = bool(status.strip())
        except Exception as exc:  # pragma: no cover - environment best effort
            env["git_commit"] = None
            env["git_dirty"] = None
            env["git_error"] = repr(exc)
        try:
            import torch

            env["torch"] = torch.__version__
            env["cuda_available"] = torch.cuda.is_available()
            env["cuda_version"] = torch.version.cuda
            if torch.cuda.is_available():
                env["gpu_count"] = torch.cuda.device_count()
                env["gpu_names"] = [
                    torch.cuda.get_device_name(i)
                    for i in range(torch.cuda.device_count())
                ]
        except Exception as exc:  # pragma: no cover - environment best effort
            env["torch_error"] = repr(exc)
        self.write_json("env.json", env)
        artifacts = []
        for path in sorted(self.run_dir.rglob("*")):
            if not path.is_file() or path.name == "artifact_manifest.json":
                continue
            artifacts.append(
                {
                    "path": str(path.relative_to(self.run_dir)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        self.write_json("artifact_manifest.json", {"artifacts": artifacts})
