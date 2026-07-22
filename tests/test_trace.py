import json

from imc_challenge.trace import RunTrace, sha256_file


def test_run_trace_writes_config_metrics_and_manifest(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("abc", encoding="utf-8")

    trace = RunTrace.create(tmp_path / "runs", "unit", {"alpha": 0.2})
    trace.write_dataset_manifest(
        name="toy",
        root=tmp_path,
        samples=[{"path": str(source), "label": 1}],
        total_samples=3,
    )
    trace.append_metric({"alpha": 0.2, "top1": 0.5})
    trace.write_csv(
        "adc_layer_metrics.csv",
        [{"layer_name": "fc", "saturation_ratio": 0.125}],
    )
    trace.finalize()

    assert (trace.run_dir / "config.json").exists()
    assert (trace.run_dir / "metrics.csv").exists()
    manifest = json.loads(
        (trace.run_dir / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["name"] == "toy"
    assert manifest["num_samples"] == 3
    assert manifest["manifested_samples"] == 1
    assert manifest["samples"][0]["sha256"] == sha256_file(source)
    env = json.loads((trace.run_dir / "env.json").read_text(encoding="utf-8"))
    assert env["git_commit"]
    assert isinstance(env["git_dirty"], bool)
    artifacts = json.loads(
        (trace.run_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    adc_artifact = next(
        item
        for item in artifacts["artifacts"]
        if item["path"] == "adc_layer_metrics.csv"
    )
    assert adc_artifact["sha256"] == sha256_file(
        trace.run_dir / "adc_layer_metrics.csv"
    )
