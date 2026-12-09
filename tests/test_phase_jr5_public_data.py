from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/phase_jr5_public_data.py"


def _module():
    spec = importlib.util.spec_from_file_location("phase_jr5_public_data_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bounded_read_retries_transient_errors_twice_with_frozen_backoff():
    module = _module()
    clock = [0.0]
    sleeps: list[float] = []
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise TimeoutError("temporary timeout")
        return b"ok"

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    result = module.retry_public_read(
        operation,
        deadline_monotonic=10.0,
        max_retries=2,
        backoff_seconds=(1.0, 2.0),
        monotonic=lambda: clock[0],
        sleep=sleep,
    )

    assert result == b"ok"
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_bounded_read_stops_when_retry_delay_would_exceed_deadline():
    module = _module()
    clock = [0.0]
    sleeps: list[float] = []
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        raise TimeoutError("temporary timeout")

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    with pytest.raises(TimeoutError, match="deadline"):
        module.retry_public_read(
            operation,
            deadline_monotonic=1.5,
            max_retries=2,
            backoff_seconds=(1.0, 2.0),
            monotonic=lambda: clock[0],
            sleep=sleep,
        )

    assert attempts == 2
    assert sleeps == [1.0]


def test_nontransient_read_errors_are_not_retried():
    module = _module()
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        raise ValueError("bad ETag")

    with pytest.raises(ValueError, match="bad ETag"):
        module.retry_public_read(
            operation,
            deadline_monotonic=100.0,
            max_retries=2,
            backoff_seconds=(1.0, 2.0),
            monotonic=lambda: 0.0,
            sleep=lambda _seconds: None,
        )

    assert attempts == 1


def test_temporary_dns_resolution_failure_is_retried():
    module = _module()
    clock = [0.0]
    sleeps: list[float] = []
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        return b"metadata"

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    result = module.retry_public_read(
        operation,
        deadline_monotonic=10.0,
        max_retries=2,
        backoff_seconds=(1.0, 2.0),
        monotonic=lambda: clock[0],
        sleep=sleep,
    )

    assert result == b"metadata"
    assert attempts == 2
    assert sleeps == [1.0]


def test_frozen_window_checks_etag_before_read_and_retries_network_timeout(monkeypatch):
    module = _module()
    clock = [0.0]
    sleeps: list[float] = []
    attempts = 0
    open_attempts = 0

    class Reader:
        etag = '"stable"'

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class Downloader:
        deadline_monotonic = 20.0

        def open_range_reader(self, _href):
            nonlocal open_attempts
            open_attempts += 1
            return Reader()

    downloader = Downloader()

    def fake_read(downloader_arg, href, **_window):
        nonlocal attempts
        reader = downloader_arg.open_range_reader(href)
        reader.close()
        attempts += 1
        if attempts <= 2:
            raise TimeoutError("temporary range timeout")
        return np.ones((2, 2), dtype=np.float32)

    monkeypatch.setattr(module.phase_j_cog, "read_cog_window", fake_read)

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    result = module.read_frozen_cog_window(
        downloader,
        "https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com/frozen.tif",
        expected_etag='"stable"',
        row_off=0,
        col_off=0,
        height=2,
        width=2,
        deadline_monotonic=20.0,
        monotonic=lambda: clock[0],
        sleep=sleep,
    )

    assert result.shape == (2, 2)
    assert attempts == open_attempts == 3
    assert sleeps == [1.0, 2.0]


def test_frozen_window_rejects_changed_etag_before_any_raster_read(monkeypatch):
    module = _module()
    raster_reads = 0

    class Reader:
        etag = '"changed"'

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class Downloader:
        deadline_monotonic = 20.0

        def open_range_reader(self, _href):
            return Reader()

    def fake_read(downloader_arg, href, **_window):
        nonlocal raster_reads
        reader = downloader_arg.open_range_reader(href)
        reader.close()
        raster_reads += 1
        return np.ones((2, 2), dtype=np.float32)

    monkeypatch.setattr(module.phase_j_cog, "read_cog_window", fake_read)

    with pytest.raises(ValueError, match="ETag"):
        module.read_frozen_cog_window(
            Downloader(),
            "https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com/frozen.tif",
            expected_etag='"frozen"',
            row_off=0,
            col_off=0,
            height=2,
            width=2,
            deadline_monotonic=20.0,
            monotonic=lambda: 0.0,
            sleep=lambda _seconds: None,
        )

    assert raster_reads == 0


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (socket.gaierror(socket.EAI_AGAIN, "temporary DNS"), "NETWORK_READ_EXHAUSTED"),
        (ValueError("source ETag differs from the frozen candidate manifest"), "SOURCE_INTEGRITY_FAILURE"),
        (OSError("disk full while writing local window"), "LOCAL_IO_FAILURE"),
        (ValueError("decoded window shape differs from freeze"), "SOURCE_INTEGRITY_FAILURE"),
    ],
)
def test_final_read_failure_category_separates_network_integrity_and_local_io(error, expected):
    module = _module()
    assert module.classify_window_failure(error) == expected


def test_pending_window_recovers_valid_atomic_npy_without_network(tmp_path):
    module = _module()
    output = tmp_path / "already_replaced.npy"
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.save(output, values, allow_pickle=False)
    record = {"status": "PENDING", "attempt_count": 1}

    recovered = module.recover_pending_window(output, record, expected_shape=(4, 4))

    assert recovered is True
    assert record["status"] == "RECOVERED_AFTER_INTERRUPTION"
    assert record["local_sha256"] == module._sha256_file(output)
    assert record["response_body_bytes"] is None
    assert record["network_response_bytes_unknown"] is True


def test_acquisition_resumes_pending_atomic_output_without_raster_read(tmp_path, monkeypatch):
    module = _module()
    output_root = tmp_path / "run"
    output_root.mkdir()
    (output_root / "window_freeze.json").write_text("{}", encoding="utf-8")
    (output_root / "metadata_discovery_manifest.json").write_text("{}", encoding="utf-8")
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}", encoding="utf-8")
    protocol = {
        "groups": [{"group_id": "g", "region_code": "tile"}],
        "q_screen": {"date_indices_zero_based": [0], "assets": ["vv"]},
    }
    frozen = {"groups": {"g": {"selected_item_ids_chronological": ["item"], "window": {"height": 3, "width": 3}}}}
    record = {"group_id": "g", "date_index": 0, "asset": "VV", "status": "PENDING", "attempt_count": 1}
    manifest = {"records": [record], "stage_calls": []}
    candidates = {"g": {"items": [{"item_id": "item", "assets": {}}]}}
    monkeypatch.setattr(module, "_load_run_contract", lambda *_: (protocol, "sha", {}, frozen, candidates, {}))
    monkeypatch.setattr(module, "_load_window_manifest", lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(module, "_check_disk_budget", lambda *_args: None)

    class Budget:
        received_bytes = 0

    class Downloader:
        budget = Budget()

    monkeypatch.setattr(module, "_new_downloader", lambda *_: Downloader())
    raster_reads = []
    monkeypatch.setattr(module, "read_frozen_cog_window", lambda *_args, **_kwargs: raster_reads.append(True))
    output = module._window_data_path(output_root, "g", "item", "VV")
    output.parent.mkdir(parents=True)
    np.save(output, np.ones((3, 3), dtype=np.float32), allow_pickle=False)

    result = module.acquire_frozen_windows(protocol_path, output_root, indices_by_group={"g": [0]}, stage="q_screen_dates")

    assert raster_reads == []
    assert result["records"][0]["status"] == "RECOVERED_AFTER_INTERRUPTION"
    assert result["records"][0]["response_body_bytes"] is None


def test_window_freeze_uses_stac_grid_and_writes_before_pixel_access(tmp_path):
    module = _module()
    protocol_path = tmp_path / "protocol.json"
    output_root = tmp_path / "run"
    metadata_root = output_root / "metadata" / "N00E039"
    sidecar_root = metadata_root / "metadata"
    sidecar_root.mkdir(parents=True)
    protocol_path.write_text(json.dumps({
        "protocol_id": "test",
        "groups": [{
            "group_id": "test_group",
            "region_code": "N00E039",
            "longitude": 39.64,
            "latitude": 0.45,
        }],
        "q_screen": {"window": {"height_pixels": 256, "width_pixels": 256}},
    }), encoding="utf-8")

    members = []
    for index in range(12):
        item_id = f"test_{index:02d}"
        relative = f"metadata/stac_{item_id}.json"
        item = {
            "id": item_id,
            "assets": {
                name: {
                    "proj:epsg": 4326,
                    "proj:shape": [5000, 5000],
                    "proj:transform": [0.0002, 0.0, 39.0, 0.0, -0.0002, 1.0],
                }
                for name in ("vv", "mask")
            },
        }
        (metadata_root / relative).write_text(json.dumps(item), encoding="utf-8")
        members.append({"item_id": item_id, "metadata_sidecar": {"path": relative}})
    (metadata_root / "candidate_manifest.json").write_text(json.dumps({
        "status": "METADATA_CANDIDATES_SELECTED_RASTER_NOT_READ",
        "items": members,
        "protected_access": {"raster_pixels_read": False},
    }), encoding="utf-8")

    result = module.freeze_pixel_windows(protocol_path, output_root)

    assert result["status"] == "FROZEN_BEFORE_ANY_RASTER_PIXEL_READ"
    assert result["groups"]["test_group"]["window"]["width"] == 256
    assert result["groups"]["test_group"]["grid"]["crs"] == "EPSG:4326"
    assert (output_root / "window_freeze.json").is_file()


def test_failed_metadata_attempt_is_preserved_and_next_attempt_is_unique(tmp_path):
    module = _module()
    partial = tmp_path / "metadata" / "N00E039"
    partial.mkdir(parents=True)
    evidence = partial / "partial_sidecar.json"
    evidence.write_text("{}", encoding="utf-8")

    next_attempt = module.next_metadata_attempt_dir(tmp_path, "N00E039")

    assert next_attempt == partial / "attempt_02"
    assert evidence.read_text(encoding="utf-8") == "{}"
    next_attempt.mkdir()
    (next_attempt / "candidate_manifest.json").write_text(json.dumps({
        "status": "METADATA_CANDIDATES_SELECTED_RASTER_NOT_READ",
    }), encoding="utf-8")
    assert module.find_successful_metadata_dir(tmp_path, "N00E039") == next_attempt


def test_q_screen_applies_only_frozen_coverage_gates_and_keeps_dev_scope():
    module = _module()
    base = np.linspace(0.1, 0.9, 256, dtype=np.float32).reshape(16, 16)
    indices = [0, 2, 4, 7, 9, 11]
    vv = {index: base * (1.0 + index / 100.0) for index in indices}
    masks = {index: np.ones((16, 16), dtype=np.uint8) for index in indices}
    masks[2][0:2, :] = 2

    result = module.evaluate_q_screen(
        vv,
        masks,
        q_indices=indices,
        reference_a_indices=[7, 9],
        reference_b_indices=[2, 4],
        minimum_valid_fraction=0.8,
        minimum_common_valid_fraction=0.7,
    )

    assert result["status"] == "Q_SCREEN_PASS_DATA_USABLE_DEVELOPMENT_ONLY"
    assert result["valid_fraction_by_index"]["2"] == 0.875
    assert result["development_only"] is True
    assert result["clean_reference_claim"] is False
    assert "enl_gate" not in result


def test_q_screen_fails_if_common_valid_coverage_is_below_frozen_floor():
    module = _module()
    base = np.ones((16, 16), dtype=np.float32)
    indices = [0, 2, 4, 7, 9, 11]
    vv = {index: base.copy() for index in indices}
    masks = {index: np.ones((16, 16), dtype=np.uint8) for index in indices}
    for index in indices[1:]:
        masks[index][:, :6] = 0

    result = module.evaluate_q_screen(
        vv,
        masks,
        q_indices=indices,
        reference_a_indices=[7, 9],
        reference_b_indices=[2, 4],
        minimum_valid_fraction=0.8,
        minimum_common_valid_fraction=0.7,
    )

    assert result["status"] == "Q_SCREEN_FAIL_COVERAGE"
    assert result["common_valid_fraction"] == 0.625


def test_final_q_read_failures_are_scoped_to_their_group():
    module = _module()
    records = [
        {"group_id": "garissa", "date_index": 4, "asset": "VV", "status": "FAILED_FINAL"},
        {"group_id": "kumasi", "date_index": 4, "asset": "VV", "status": "COMPLETE"},
        {"group_id": "kumasi", "date_index": 4, "asset": "MASK", "status": "COMPLETE"},
    ]

    assert module.groups_with_final_q_read_failures(
        records,
        q_indices=[0, 2, 4],
        assets=["VV", "MASK"],
    ) == {"garissa"}


def test_q_screen_marks_incomplete_group_and_still_screens_complete_group(tmp_path, monkeypatch):
    module = _module()
    output_root = tmp_path / "run"
    output_root.mkdir()
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}", encoding="utf-8")
    protocol = {
        "protocol_id": "phase_jr5_public_geographic_extension_v1_20261207",
        "groups": [
            {"group_id": "garissa", "region_code": "N00E039"},
            {"group_id": "kumasi", "region_code": "N06W002"},
        ],
        "q_screen": {
            "date_indices_zero_based": [0],
            "engineering_screen": {
                "minimum_valid_fraction_per_date": 0.8,
                "minimum_common_valid_fraction": 0.7,
            },
        },
        "metadata_selection": {
            "split_if_q_screen_passes": {
                "reference_a_indices_zero_based": [],
                "reference_b_indices_zero_based": [],
            }
        },
    }
    frozen = {
        "groups": {
            group_id: {
                "selected_item_ids_chronological": [f"{group_id}_date0"],
                "window": {"row_off": 2, "col_off": 3, "height": 4, "width": 4},
            }
            for group_id in ("garissa", "kumasi")
        }
    }
    monkeypatch.setattr(
        module,
        "_load_run_contract",
        lambda *_args: (protocol, "protocol-sha", {}, frozen, {}, {}),
    )
    (output_root / "window_freeze.json").write_text("{}", encoding="utf-8")
    kumasi_rows = []
    for asset, values in (
        ("VV", np.arange(16, dtype=np.float32).reshape(4, 4)),
        ("MASK", np.ones((4, 4), dtype=np.uint8)),
    ):
        path = module._window_data_path(output_root, "kumasi", "kumasi_date0", asset)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, values, allow_pickle=False)
        kumasi_rows.append({
            "group_id": "kumasi",
            "date_index": 0,
            "asset": asset,
            "status": "COMPLETE",
            "local_path": str(path.relative_to(output_root)),
            "local_sha256": module._sha256_file(path),
        })
    manifest = {
        "records": [
            {"group_id": "garissa", "date_index": 0, "asset": "VV", "status": "FAILED_FINAL", "error_type": "TimeoutError"},
            *kumasi_rows,
        ]
    }
    (output_root / "window_data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = module.screen_q_windows(protocol_path, output_root)

    assert result["status"] == "Q_SCREEN_INCOMPLETE_NETWORK"
    assert result["groups"]["garissa"]["status"] == "Q_SCREEN_UNASSESSABLE_NETWORK_READ_FAILURE"
    assert result["groups"]["garissa"]["eligible_for_remaining_dates_read"] is False
    assert result["groups"]["kumasi"]["eligible_for_remaining_dates_read"] is True
    assert result["test_set_accessed"] is False


@pytest.mark.parametrize(
    ("command", "expected_status"),
    [
        ("freeze-windows", "FROZEN"),
        ("read-q", "REQUESTED_WINDOWS_COMPLETE"),
        ("screen-q", "Q_SCREEN_PASS_DATA_USABLE_DEVELOPMENT_ONLY"),
        ("read-remaining", "REQUESTED_WINDOWS_COMPLETE"),
    ],
)
def test_cli_exposes_frozen_jr5_workflow_commands(monkeypatch, capsys, command, expected_status):
    module = _module()
    calls = []
    protocol = {
        "protocol_id": "phase_jr5_public_geographic_extension_v1_20261207",
        "q_screen": {"date_indices_zero_based": [0, 2, 4, 7, 9, 11]},
        "groups": [{"group_id": "test_group"}],
    }

    monkeypatch.setattr(module, "_load_protocol", lambda _path: protocol)

    def fake_freeze(protocol, output_root):
        calls.append(("freeze", protocol, output_root))
        return {"status": "FROZEN", "groups": {"test_group": {}}}

    def fake_acquire(protocol, output_root, *, indices_by_group, stage):
        calls.append(("acquire", protocol, output_root, indices_by_group, stage))
        return {"status": "REQUESTED_WINDOWS_COMPLETE", "records": []}

    def fake_screen(protocol, output_root):
        calls.append(("screen", protocol, output_root))
        return {"status": "Q_SCREEN_PASS_DATA_USABLE_DEVELOPMENT_ONLY", "groups": {"test_group": {}}}

    def fake_remaining(protocol, output_root):
        calls.append(("remaining", protocol, output_root))
        return {"status": "REQUESTED_WINDOWS_COMPLETE", "records": []}

    monkeypatch.setattr(module, "freeze_pixel_windows", fake_freeze)
    monkeypatch.setattr(module, "acquire_frozen_windows", fake_acquire)
    monkeypatch.setattr(module, "screen_q_windows", fake_screen)
    monkeypatch.setattr(module, "acquire_remaining_windows", fake_remaining)

    assert module.main([command, "--protocol", "protocol.json", "--output-root", "out"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == expected_status
    assert calls
