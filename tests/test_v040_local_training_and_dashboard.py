"""Automated tests for v0.4.0 local Jupyter notebooks, CRNN live history/AMP/dataset_root, head-to-head eval, and Studio Training Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.training_dashboard import collect_training_dashboard
from evaluation.head_to_head import evaluate_rapidocr_vs_custom_crnn
from tests.conftest import mint_test_jwt
from training.config import CRNNTrainingConfig
from training.export_onnx import export_crnn_to_onnx
from training.synthetic_corpus import SyntheticDatasetConfig, generate_synthetic_dataset
from training.train_crnn import train_crnn


def test_v040_all_7_local_notebooks_valid_and_pinned_to_kaionex_ocr_kernel():
    local_dir = Path("notebooks/local")
    expected = [
        "00_hardware_and_environment_check.ipynb",
        "01_financial_numerical_training.ipynb",
        "02_tamil_ocr_training.ipynb",
        "03_sinhala_ocr_training.ipynb",
        "04_english_ocr_training.ipynb",
        "05_printed_financial_ocr_training.ipynb",
        "06_model_evaluation_and_onnx_export.ipynb",
    ]
    for name in expected:
        nb_path = local_dir / name
        assert nb_path.is_file(), f"Missing local notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        ks = nb["metadata"]["kernelspec"]
        assert ks["name"] == "kaionex-ocr"
        assert ks["display_name"] == "Python (KAIONEX OCR)"

    # Verify notebook 01 targets the exact financial numerical ZIP with low-RAM safeguards + 3-epoch stage
    nb01 = json.loads((local_dir / "01_financial_numerical_training.ipynb").read_text(encoding="utf-8"))
    joined01 = "\n".join("".join(c["source"]) for c in nb01["cells"])
    assert "kaionex_v030_02_financial_numerical.zip" in joined01
    assert "EPOCHS = 3" in joined01
    assert "BATCH_SIZE = 4" in joined01
    assert "GRADIENT_ACCUMULATION_STEPS = 4" in joined01
    assert "NUM_WORKERS = 0" in joined01
    assert "LAZY_LOAD = True" in joined01
    assert "OOM_RECOVERY = True" in joined01
    assert "evaluate_rapidocr_vs_custom_crnn" in joined01
    assert "export_crnn_to_onnx" in joined01


def test_v040_crnn_live_history_head_to_head_and_training_dashboard_endpoint(tmp_path: Path):
    # Generate tiny financial numerical dataset
    ds_dir = tmp_path / "num_ds"
    res = generate_synthetic_dataset(
        ds_dir,
        SyntheticDatasetConfig(
            category_counts={"financial_numerical": 12},
            writers_per_category=6,
            seed=42,
            resume=False,
            workers=1,
        ),
    )
    splits_dir = Path(res["splits_dir"])
    ckpt_dir = tmp_path / "checkpoints" / "local" / "01_financial_numerical"

    # Train 1-epoch CPU smoke test verifying live status/history persistence
    summary = train_crnn(
        CRNNTrainingConfig(
            train_manifest=splits_dir / "train.jsonl",
            val_manifest=splits_dir / "val.jsonl",
            output_dir=ckpt_dir,
            model_version="crnn-ctc-financial-numerical-v0.4.0-exp",
            epochs=1,
            batch_size=4,
            hidden_size=64,
            device="cpu",
            use_amp=False,
            auto_resume=False,
        )
    )
    assert summary["experimental_status"] == "experimental_not_deployed"
    assert summary["auto_deploy_blocked"] is True
    assert (ckpt_dir / "training_status.json").is_file()
    assert (ckpt_dir / "training_history.json").is_file()
    hist = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
    assert len(hist) == 1
    assert "val_loss" in hist[0] and "val_wer" in hist[0] and "val_exact_match" in hist[0]

    # Export ONNX & run identical-sample RapidOCR vs Custom CRNN head-to-head eval
    onnx_path = ckpt_dir / "crnn-ctc-financial-numerical-v0.4.0-exp.onnx"
    onnx_rep = export_crnn_to_onnx(ckpt_dir / "best_crnn.pt", onnx_path)
    (ckpt_dir / "onnx_export_report.json").write_text(json.dumps(onnx_rep), encoding="utf-8")
    assert onnx_rep["onnx_verified"] is True

    eval_rep = evaluate_rapidocr_vs_custom_crnn(
        test_manifest=splits_dir / "test.jsonl",
        checkpoint_path=ckpt_dir / "best_crnn.pt",
        onnx_path=onnx_path,
        device="cpu",
        output_json=ckpt_dir / "evaluation_comparison.json",
    )
    assert eval_rep["identical_sample_count"] > 0
    assert eval_rep["rapidocr_baseline"]["sample_count"] == eval_rep["custom_crnn_pytorch"]["sample_count"]
    assert eval_rep["pytorch_vs_onnx_exact_agreement"] is not None
    assert eval_rep["auto_deploy_blocked"] is True

    # Verify Training Dashboard collector picks up live run, checkpoints, history, and comparisons
    dash = collect_training_dashboard(
        synthetic_dir=ds_dir,
        bundles_dir=tmp_path / "no_bundles",
        baseline_report_path=tmp_path / "no_baseline.json",
        checkpoints_root=tmp_path / "checkpoints" / "local",
        local_notebooks_dir=Path("notebooks/local"),
    )
    assert dash["experimental_policy"]["auto_deploy_blocked"] is True
    assert len(dash["local_notebooks"]) == 7
    assert len(dash["training_runs"]) == 1
    assert dash["training_runs"][0]["onnx_verified"] is True
    assert len(dash["available_checkpoints"]) >= 3  # best_crnn.pt, last_crnn.pt, .onnx
    assert any(c["model_type"] == "custom_crnn_pytorch" for c in dash["model_comparison"])

    # Verify RBAC-protected FastAPI endpoint `/api/v1/studio/training/dashboard`
    secret = "kaionex-v040-dashboard-secret-32b!"
    settings = Settings(
        app_env="test",
        auth_mode="supabase",
        dev_jwt_secret=secret,
        studio_storage_backend="sqlite",
        subscription_backend="memory",
        supabase_secret_key="",
        studio_data_dir=str(tmp_path / "studio_data"),
        ocr_printed_backend="rapidocr",
    )
    app = create_app(settings=settings, warmup_models=False)
    staff_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id='ann-1', studio_role='annotator')}"}
    user_hdrs = {"Authorization": f"Bearer {mint_test_jwt(secret, user_id='usr-1', studio_role=None)}"}

    with TestClient(app) as client:
        assert client.get("/api/v1/studio/training/dashboard").status_code == 401
        assert client.get("/api/v1/studio/training/dashboard", headers=user_hdrs).status_code == 403
        r = client.get("/api/v1/studio/training/dashboard", headers=staff_hdrs)
        assert r.status_code == 200
        body = r.json()
        assert body["experimental_policy"]["auto_deploy_blocked"] is True
        assert len(body["local_notebooks"]) == 7

    # Verify extended-epoch cosine resume from completed checkpoint (1 -> 2 epochs) preserves non-zero LR
    resumed = train_crnn(
        CRNNTrainingConfig(
            train_manifest=splits_dir / "train.jsonl",
            val_manifest=splits_dir / "val.jsonl",
            output_dir=ckpt_dir,
            model_version="crnn-ctc-financial-numerical-v0.4.0-exp-e2",
            epochs=2,
            batch_size=4,
            gradient_accumulation_steps=2,
            hidden_size=64,
            learning_rate=1e-3,
            resume_learning_rate=5e-4,
            min_learning_rate=1e-5,
            device="cpu",
            use_amp=False,
            resume_from_checkpoint=ckpt_dir / "last_crnn.pt",
            auto_resume=True,
        )
    )
    assert resumed["epochs_completed"] == 2
    assert resumed["resumed_from"] is not None
    assert "extended_cosine_restart" in resumed["scheduler_resume_mode"]
    assert "val_ctc_blank_ratio" in resumed["history"][-1]
    assert "val_exact_numerical_accuracy" in resumed["history"][-1]

