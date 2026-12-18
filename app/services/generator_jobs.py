"""Background job manager for KAIONEX OCR Studio Synthetic Dataset Generator."""

from __future__ import annotations

import base64
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from training.finetune_paddle import prepare_paddleocr_finetune_bundle
from training.synthetic_corpus import (
    AugmentationOptions,
    SyntheticDatasetConfig,
    generate_synthetic_dataset,
)


@dataclass
class GeneratorJobState:
    job_id: str
    status: str = "queued"  # queued | running | completed | failed
    generated_count: int = 0
    total_target: int = 0
    current_category: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    output_dir: str = ""
    summary: dict[str, Any] | None = None
    bundle_export: dict[str, Any] | None = None
    error: str | None = None


class SyntheticGeneratorJobManager:
    """Thread-safe manager executing synthetic dataset generation jobs in the background."""

    def __init__(self, root_dir: str | Path = "tmp/studio_data/generated") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, GeneratorJobState] = {}

    def start_job(self, config: SyntheticDatasetConfig) -> dict[str, Any]:
        job_id = f"gen_{uuid.uuid4().hex[:10]}"
        total_target = sum(max(0, int(v)) for v in config.category_counts.values())
        if total_target <= 0:
            raise ValueError("At least one category must have sample count > 0.")
        if total_target > 50000:
            raise ValueError("Maximum single-job sample count is 50,000.")

        out_dir = self.root_dir / job_id
        state = GeneratorJobState(
            job_id=job_id,
            status="queued",
            total_target=total_target,
            output_dir=str(out_dir),
        )
        with self._lock:
            self._jobs[job_id] = state

        worker = threading.Thread(
            target=self._run_worker,
            args=(job_id, out_dir, config),
            daemon=True,
        )
        worker.start()
        return self.get_job(job_id, include_previews=False) or {}

    def _run_worker(self, job_id: str, out_dir: Path, config: SyntheticDatasetConfig) -> None:
        with self._lock:
            st = self._jobs[job_id]
            st.status = "running"
            st.started_at = time.time()

        def _on_progress(done: int, total: int, cat: str) -> None:
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur:
                    cur.generated_count = done
                    cur.total_target = total
                    cur.current_category = cat

        try:
            summary = generate_synthetic_dataset(out_dir, config, progress_callback=_on_progress)
            with self._lock:
                st = self._jobs[job_id]
                st.status = "completed"
                st.generated_count = summary["total_samples"]
                st.finished_at = time.time()
                st.summary = summary
        except Exception as exc:
            with self._lock:
                st = self._jobs[job_id]
                st.status = "failed"
                st.finished_at = time.time()
                st.error = str(exc)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:20]
            return [self._serialize(j, include_previews=False) for j in items]

    def get_job(self, job_id: str, *, include_previews: bool = True) -> dict[str, Any] | None:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                return None
            return self._serialize(st, include_previews=include_previews)

    def export_training_bundle(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None or st.status != "completed" or not st.summary:
                raise ValueError(f"Generator job '{job_id}' is not completed yet.")
            out_dir = Path(st.output_dir)
            splits_dir = Path(st.summary["splits_dir"])

        paddle_dir = out_dir / "paddleocr_bundle"
        cfg_path = prepare_paddleocr_finetune_bundle(
            splits_dir / "train.jsonl",
            splits_dir / "val.jsonl",
            paddle_dir,
            lang_tag="ta_si_en",
        )
        export_info = {
            "job_id": job_id,
            "splits_dir": str(splits_dir),
            "crnn_manifests": {
                "train": str(splits_dir / "train.jsonl"),
                "val": str(splits_dir / "val.jsonl"),
                "test": str(splits_dir / "test.jsonl"),
            },
            "paddleocr_config": str(cfg_path),
            "paddleocr_dict": str(paddle_dir / "kaionex_ta_si_en_dict.txt"),
            "readiness_summary": str(out_dir / "dataset_summary.json"),
        }
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].bundle_export = export_info
        return export_info

    @staticmethod
    def _serialize(st: GeneratorJobState, *, include_previews: bool) -> dict[str, Any]:
        pct = round((st.generated_count / st.total_target) * 100.0, 1) if st.total_target > 0 else 0.0
        elapsed = (
            round((st.finished_at or time.time()) - st.started_at, 2)
            if st.started_at is not None
            else 0.0
        )
        payload: dict[str, Any] = {
            "job_id": st.job_id,
            "status": st.status,
            "generated_count": st.generated_count,
            "total_target": st.total_target,
            "progress_percent": pct,
            "current_category": st.current_category,
            "elapsed_seconds": elapsed,
            "output_dir": st.output_dir,
            "bundle_export": st.bundle_export,
            "error": st.error,
        }
        if st.summary:
            summary_copy = {k: v for k, v in st.summary.items() if k != "previews"}
            payload["summary"] = summary_copy
            if include_previews:
                enriched_previews: list[dict[str, Any]] = []
                for prev in st.summary.get("previews", [])[:16]:
                    p = Path(str(prev["image_path"]))
                    data_uri = ""
                    if p.is_file():
                        data_uri = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
                    enriched_previews.append({**prev, "image_data_uri": data_uri})
                payload["previews"] = enriched_previews
        return payload
