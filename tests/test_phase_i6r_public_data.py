from __future__ import annotations

import importlib
from datetime import date, timedelta

import pytest

try:
    public_data = importlib.import_module("scripts.phase_i6r_public_data")
except ModuleNotFoundError:
    public_data = None


def _item(item_id: str, day: date, *, mode: str = "IW", platform: str = "sentinel-1a", orbit: int = 14, direction: str = "ascending", pols: list[str] | None = None, region: str = "S27E024") -> dict:
    return {
        "id": item_id,
        "type": "Feature",
        "stac_version": "1.0.0",
        "properties": {
            "datetime": f"{day.isoformat()}T16:55:14Z",
            "platform": platform,
            "odc:product": "s1_rtc",
            "odc:region_code": region,
            "sar:instrument_mode": mode,
            "sar:polarizations": pols or ["VV", "VH"],
            "sat:relative_orbit": orbit,
            "sat:orbit_state": direction,
        },
        "assets": {
            "vv": {"href": f"s3://deafrica-sentinel-1/s1_rtc/{region}/{day.year}/VV.tif"},
            "mask": {"href": f"s3://deafrica-sentinel-1/s1_rtc/{region}/{day.year}/MASK.tif"},
        },
    }


def test_time_series_selects_12_evenly_spaced_same_orbit_iw_vv_dates():
    assert public_data is not None, "Phase I6-R public data helper is missing"
    start = date(2023, 1, 1)
    eligible = [_item(f"a-{i:02d}", start + timedelta(days=i * 12)) for i in range(13)]
    ineligible = [_item(f"sm-{i:02d}", start + timedelta(days=i * 7), mode="SM") for i in range(20)]

    chosen = public_data.select_time_series(eligible + ineligible)

    assert [item["id"] for item in chosen] == ["a-00", "a-01", "a-02", "a-03", "a-04", "a-05", "a-07", "a-08", "a-09", "a-10", "a-11", "a-12"]
    assert len({item["properties"]["datetime"][:10] for item in chosen}) == 12


def test_split_roles_are_exactly_two_five_five_and_pairwise_disjoint():
    assert public_data is not None, "Phase I6-R public data helper is missing"
    start = date(2023, 1, 1)
    items = [_item(f"i-{i:02d}", start + timedelta(days=i * 12)) for i in range(12)]

    roles = public_data.assign_split_roles(items)

    assert roles == {
        "input": ["i-00", "i-11"],
        "reference_A": ["i-01", "i-03", "i-05", "i-07", "i-09"],
        "reference_B": ["i-02", "i-04", "i-06", "i-08", "i-10"],
    }
    assert set(roles["input"]).isdisjoint(roles["reference_A"] + roles["reference_B"])
    assert set(roles["reference_A"]).isdisjoint(roles["reference_B"])


def test_s3_listing_parser_preserves_object_key_etag_and_size():
    assert public_data is not None, "Phase I6-R public data helper is missing"
    xml = b'''<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated><Contents><Key>s1_rtc/S27E024/2023/01/04/a/a_metadata.json</Key><ETag>"abc123"</ETag><Size>4461</Size></Contents></ListBucketResult>'''

    assert public_data.parse_s3_listing(xml) == [
        {"key": "s1_rtc/S27E024/2023/01/04/a/a_metadata.json", "etag": '"abc123"', "size": 4461}
    ]


def test_card4l_parser_returns_distinct_source_grd_product_ids():
    assert public_data is not None, "Phase I6-R public data helper is missing"
    xml = b'''<Metadata><SourceProducts><SourceProduct><ProductID>S1A_IW_GRDH_1SDV_20230104T165539_20230104T165604_046636_0596F8_AE4D</ProductID></SourceProduct><SourceProduct><ProductID>S1A_IW_GRDH_1SDV_20230104T165514_20230104T165539_046636_0596F8_C197</ProductID></SourceProduct></SourceProducts></Metadata>'''

    assert public_data.card4l_source_product_ids(xml) == [
        "S1A_IW_GRDH_1SDV_20230104T165539_20230104T165604_046636_0596F8_AE4D",
        "S1A_IW_GRDH_1SDV_20230104T165514_20230104T165539_046636_0596F8_C197",
    ]


def test_asset_conversion_accepts_only_public_deafrica_bucket_and_log_strips_query():
    assert public_data is not None, "Phase I6-R public data helper is missing"

    assert public_data.source_asset_url("s3://deafrica-sentinel-1/s1_rtc/x/VV.tif") == "https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com/s1_rtc/x/VV.tif"
    assert public_data.sanitize_url_for_log("https://example.org/path/file.tif?sig=secret&token=secret") == "https://example.org/path/file.tif"
    with pytest.raises(ValueError, match="only the public DE Africa bucket"):
        public_data.source_asset_url("s3://private-bucket/x.tif")


def test_oversize_response_bytes_are_still_counted_before_request_is_rejected(monkeypatch):
    assert public_data is not None, "Phase I6-R public data helper is missing"

    class FakeResponse:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __init__(self):
            self.body = b"1234"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size):
            chunk, self.body = self.body[:size], self.body[size:]
            return chunk

    monkeypatch.setattr(public_data, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    budget = public_data.TransferBudget(100)

    with pytest.raises(RuntimeError, match="per-request byte cap"):
        public_data._fetch_bytes(
            "https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com/sample.json",
            budget=budget,
            maximum_response_bytes=3,
        )

    assert budget.received_bytes == 4


def test_metadata_records_sort_by_object_key_without_comparing_dicts():
    assert public_data is not None, "Phase I6-R public data helper is missing"
    sorter = getattr(public_data, "sort_objects_by_key", None)
    assert callable(sorter), "metadata records need an explicit key-based ordering function"

    records = [{"key": "s1_rtc/z_metadata.json"}, {"key": "s1_rtc/a_metadata.json"}]

    assert sorter(records) == [{"key": "s1_rtc/a_metadata.json"}, {"key": "s1_rtc/z_metadata.json"}]


def test_access_records_append_one_complete_json_line_per_request(tmp_path):
    assert public_data is not None, "Phase I6-R public data helper is missing"
    writer = getattr(public_data, "append_access_record", None)
    assert callable(writer), "successful requests need incremental access-log writes"
    path = tmp_path / "access_log.jsonl"

    writer(path, {"kind": "list", "received_body_bytes": 10})
    writer(path, {"kind": "sidecar", "received_body_bytes": 20})

    assert path.read_text().splitlines() == [
        '{"kind": "list", "received_body_bytes": 10}',
        '{"kind": "sidecar", "received_body_bytes": 20}',
    ]


def test_candidate_csv_exports_rows_without_nested_manifest_only_fields(tmp_path):
    assert public_data is not None, "Phase I6-R public data helper is missing"
    exporter = getattr(public_data, "write_candidate_csv", None)
    assert callable(exporter), "candidate metadata needs an explicit CSV projection"
    path = tmp_path / "candidate_manifest.csv"
    records = [
        {
            "item_id": "S27E024_2023_01_04_0596F8",
            "role": "input",
            "acquisition_utc": "2023-01-04T16:55:14Z",
            "platform": "sentinel-1a",
            "relative_orbit": 14,
            "orbit_direction": "ascending",
            "instrument_mode": "IW",
            "polarizations": ["VV", "VH"],
            "region_code": "S27E024",
            "epsg": 4326,
            "source_grd_product_ids": ["S1A_IW_GRDH_fixture"],
            "raster_acquired": False,
            "assets": {"vv": {"href": "https://example.invalid/VV.tif"}},
            "metadata_sidecar": {"sha256": "fixture"},
        }
    ]

    exporter(path, records)

    import csv

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["item_id"] == "S27E024_2023_01_04_0596F8"
    assert rows[0]["polarizations"] == '["VV", "VH"]'
    assert "assets" not in rows[0]
