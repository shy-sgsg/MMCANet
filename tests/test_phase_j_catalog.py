from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import phase_j_catalog as catalog


def _item(day: int, *, region="S04E031", platform="sentinel-1a", orbit="ascending", relative_orbit=101):
    moment = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
    stamp = moment.isoformat().replace("+00:00", "Z")
    return {
        "type": "Feature",
        "id": f"item-{day}",
        "collection": "s1_rtc",
        "assets": {
            "vv": {"href": f"s3://deafrica-sentinel-1/{region}/{day}_VV.tif"},
            "mask": {"href": f"s3://deafrica-sentinel-1/{region}/{day}_MASK.tif"},
        },
        "properties": {
            "datetime": stamp,
            "odc:region_code": region,
            "platform": platform,
            "sat:orbit_state": orbit,
            "sat:relative_orbit": relative_orbit,
            "sar:instrument_mode": "IW",
            "sar:polarizations": ["VV", "VH"],
        },
    }


def test_region_code_uses_tile_containing_candidate_bbox_center():
    assert catalog.region_code_for_bbox([31.2, -3.8, 31.8, -3.2]) == "S04E031"
    assert catalog.region_code_for_bbox([15.2, 13.2, 15.8, 13.8]) == "N13E015"


def test_group_selection_uses_one_platform_orbit_and_shortest_32_date_window():
    items = [_item(day) for day in range(0, 400, 10)]
    items += [_item(395, platform="sentinel-1c")]
    items += [_item(396, orbit="descending", relative_orbit=123)]
    selection = catalog.select_series(items, expected_region_code="S04E031", preferred_count=32, minimum_count=24)

    assert selection["status"] == "candidate"
    assert selection["selected_count"] == 32
    assert selection["platform"] == "sentinel-1a"
    assert selection["orbit_state"] == "ascending"
    assert selection["relative_orbit"] == 101
    assert selection["span_days"] == 310
    assert len(selection["items"]) == 32


def test_group_selection_rejects_missing_assets_and_wrong_polarization():
    feature = _item(0)
    feature["assets"].pop("mask")
    wrong_pol = _item(1)
    wrong_pol["properties"]["sar:polarizations"] = ["VH"]

    selection = catalog.select_series([feature, wrong_pol], expected_region_code="S04E031")

    assert selection["status"] == "insufficient_dates"
    assert selection["eligible_count"] == 0


def test_role_assignment_is_reproducible_disjoint_and_balanced_across_time_halves():
    items = [_item(day) for day in range(32)]

    first = catalog.assign_temporal_roles(items, seed=20261203)
    second = catalog.assign_temporal_roles(items, seed=20261203)

    assert first == second
    assert {role: sum(row["role"] == role for row in first) for role in "QABI"} == {
        "Q": 8, "A": 11, "B": 11, "I": 2
    }
    for half in (first[:16], first[16:]):
        assert {role: sum(row["role"] == role for row in half) for role in "QABI"} in (
            {"Q": 4, "A": 6, "B": 5, "I": 1},
            {"Q": 4, "A": 5, "B": 6, "I": 1},
        )


def test_catalog_checkpoints_completed_regions_and_records_timeout_without_retry(tmp_path):
    class FakeDownloader:
        def __init__(self):
            self.calls = []

        def fetch_metadata(self, url, *, maximum_response_bytes):
            self.calls.append(url)
            if "bbox=2.2" in url:
                raise TimeoutError("fixture timeout")
            return json.dumps({"type": "FeatureCollection", "features": [], "links": []}).encode()

    plan = {
        "endpoint": "https://explorer.digitalearth.africa/stac",
        "collection": "s1_rtc",
        "datetime": "2024-01-01T00:00:00Z/2024-12-31T23:59:59Z",
        "query_limit": 100,
        "candidate_regions": [
            {"label": "first", "bbox": [1.2, 1.2, 1.8, 1.8], "proposed_role": "development"},
            {"label": "second", "bbox": [2.2, 2.2, 2.8, 2.8], "proposed_role": "evaluation"},
        ],
    }
    downloader = FakeDownloader()
    checkpoint = tmp_path / "catalog.json"

    result = catalog.run_catalog_search(downloader, plan, checkpoint_path=checkpoint)

    assert len(downloader.calls) == 2
    assert result["regions"][0]["pagination_complete"] is True
    assert result["regions"][1]["search_error"] == "TimeoutError: fixture timeout"
    saved = json.loads(checkpoint.read_text())
    assert saved["regions"][0]["label"] == "first"
    assert saved["regions"][1]["label"] == "second"


def test_catalog_honors_frozen_24_date_selection_plan():
    class FakeDownloader:
        def fetch_metadata(self, _url, *, maximum_response_bytes):
            assert maximum_response_bytes == 2 * 1024 * 1024
            return json.dumps({"type": "FeatureCollection", "features": [_item(day, region="S05E004") for day in range(32)], "links": []}).encode()

    plan = {
        "endpoint": "https://explorer.digitalearth.africa/stac",
        "collection": "s1_rtc",
        "datetime": "2024-01-01T00:00:00Z/2024-12-31T23:59:59Z",
        "query_limit": 100,
        "selection": {"preferred_count": 24, "minimum_count": 24},
        "candidate_regions": [{"label": "S05E004", "bbox": [4.2, -4.8, 4.8, -4.2], "proposed_role": "development"}],
    }

    result = catalog.run_catalog_search(FakeDownloader(), plan)

    assert result["regions"][0]["series"]["selected_count"] == 24


def test_metadata_catalog_freeze_persists_24_date_roles_and_q_window():
    items = [_item(day, region="S05E004") for day in range(24)]
    for item in items:
        item["bbox"] = [4.05, -4.95, 4.95, -4.05]
    series = catalog.select_series(items, expected_region_code="S05E004", preferred_count=24, minimum_count=24)
    plan = {
        "frozen_at_utc": "2026-12-03T11:23:06Z",
        "freeze_id": "PHASE-J-GROUPS-AND-DATES-V4",
        "selection": {"preferred_count": 24, "role_counts": {"Q": 6, "A": 8, "B": 8, "I": 2}},
        "candidate_regions": [{"label": "S05E004", "bbox": [4.2, -4.8, 4.8, -4.2], "proposed_role": "development"}],
    }
    result = {
        "plan_sha256": "plan-sha",
        "regions": [{"label": "S05E004", "expected_region_code": "S05E004", "pagination_complete": True, "search_error": None, "series": series}],
    }

    frozen = catalog.freeze_candidate_catalog(plan, result, plan_sha256="plan-sha", catalog_sha256="catalog-sha")

    group = frozen["groups"][0]
    assert group["role_assignment"]["counts"] == {"Q": 6, "A": 8, "B": 8, "I": 2}
    assert group["pixel_window"]["height"] == group["pixel_window"]["width"] == 256
    assert frozen["candidate_catalog_sha256"] == "catalog-sha"
    assert frozen["freeze_id"] == "PHASE-J-GROUPS-AND-DATES-V4"
    assert frozen["design"]["member_count"] == 24


def test_metadata_freeze_rejects_centers_overlapping_prior_phases():
    items = [_item(day, region="S05E004") for day in range(24)]
    for item in items:
        item["bbox"] = [4.05, -4.95, 4.95, -4.05]
    series = catalog.select_series(items, expected_region_code="S05E004", preferred_count=24, minimum_count=24)
    plan = {
        "frozen_at_utc": "2026-12-03T11:23:06Z",
        "candidate_regions": [{"label": "S05E004", "bbox": [4.2, -4.8, 4.8, -4.2], "proposed_role": "evaluation"}],
        "excluded_group_centers": [{"label": "prior", "center_lon": 4.5, "center_lat": -4.5}],
    }
    result = {
        "regions": [{"label": "S05E004", "expected_region_code": "S05E004", "pagination_complete": True, "search_error": None, "series": series}],
    }

    try:
        catalog.freeze_candidate_catalog(plan, result, plan_sha256="plan", catalog_sha256="catalog")
    except ValueError as exc:
        assert "candidate group centers overlap" in str(exc)
    else:
        raise AssertionError("an overlapping candidate was frozen")
