"""Phase L 逐批流式结果写入与冻结样本集合校验。"""
from __future__ import annotations

import csv
import math
from numbers import Real
from pathlib import Path
from typing import Iterable, Mapping, Sequence


_KEY_FIELDS = ("method_id", "seed", "cohort", "group_id")


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是整数")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if isinstance(value, Real) and float(value) != parsed:
        raise ValueError(f"{name} 必须是整数")
    return parsed


def _key(values: Mapping[str, object]) -> tuple[str, int, str, int]:
    missing = [field for field in _KEY_FIELDS if field not in values]
    if missing:
        raise ValueError(f"结果行缺少配对键字段：{missing}")
    return (
        str(values["method_id"]),
        _integer(values["seed"], "seed"),
        str(values["cohort"]),
        _integer(values["group_id"], "group_id"),
    )


def _normalize_key(value: Sequence[object]) -> tuple[str, int, str, int]:
    if len(value) != 4:
        raise ValueError("冻结配对键必须包含 method_id、seed、cohort、group_id")
    return (str(value[0]), _integer(value[1], "seed"), str(value[2]), _integer(value[3], "group_id"))


class PhaseLScreenWriter:
    """结果每批只写一次，并按冻结配对键拒绝重复、额外和缺失样本。"""

    def __init__(
        self,
        path: str | Path,
        fieldnames: Sequence[str],
        expected_keys: Iterable[Sequence[object]],
    ) -> None:
        self.path = Path(path)
        self.fieldnames = tuple(fieldnames)
        if len(set(self.fieldnames)) != len(self.fieldnames):
            raise ValueError("CSV fieldnames 不得重复")
        if any(field not in self.fieldnames for field in _KEY_FIELDS):
            raise ValueError(f"CSV 必须包含配对键字段：{_KEY_FIELDS}")
        raw_expected = [_normalize_key(key) for key in expected_keys]
        self.expected_keys = set(raw_expected)
        if not self.expected_keys:
            raise ValueError("冻结配对键集合不能为空")
        if len(self.expected_keys) != len(raw_expected):
            raise ValueError("冻结配对键集合含重复项")

        self._seen: set[tuple[str, int, str, int]] = set()
        self._stream = self.path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._stream, fieldnames=self.fieldnames, extrasaction="raise")
        self._writer.writeheader()
        self._stream.flush()
        self._closed = False

    def append_batch(self, rows: Sequence[Mapping[str, object]]) -> None:
        if self._closed:
            raise ValueError("结果文件已关闭")
        prepared: list[dict[str, object]] = []
        batch_keys: list[tuple[str, int, str, int]] = []
        batch_seen: set[tuple[str, int, str, int]] = set()
        required_fields = set(self.fieldnames)
        for row in rows:
            if set(row) != required_fields:
                missing = sorted(required_fields - set(row))
                extra = sorted(set(row) - required_fields)
                raise ValueError(f"结果行字段与冻结表头不符；缺少={missing}，额外={extra}")
            key = _key(row)
            if key not in self.expected_keys:
                raise ValueError(f"结果行配对键不在冻结样本集合中：{key}")
            if key in self._seen or key in batch_seen:
                raise ValueError(f"结果行配对键重复：{key}")
            batch_seen.add(key)
            batch_keys.append(key)
            cooked = dict(row)
            for field, value in cooked.items():
                if isinstance(value, Real) and not isinstance(value, bool) and not math.isfinite(float(value)):
                    raise ValueError(f"结果行字段 {field} 必须为 finite")
            prepared.append(cooked)

        self._writer.writerows(prepared)
        self._stream.flush()
        self._seen.update(batch_keys)

    def finalize(self) -> int:
        if self._closed:
            raise ValueError("结果文件已关闭")
        missing = self.expected_keys - self._seen
        if missing:
            first = sorted(missing)[:3]
            self._stream.close()
            self._closed = True
            raise ValueError(f"结果行缺少 {len(missing)} 个冻结配对键，例如：{first}")
        self._stream.flush()
        self._stream.close()
        self._closed = True
        return len(self._seen)

    def abort(self) -> None:
        """关闭未完成结果文件并保留其失败证据，不执行缺失样本补写。"""
        if self._closed:
            return
        self._stream.flush()
        self._stream.close()
        self._closed = True
