"""Tests for Daft-specific behaviour which Narwhals' own test suite doesn't cover."""

from __future__ import annotations

from decimal import Decimal
from io import StringIO
from typing import TYPE_CHECKING, Any

import daft
import pytest
from narwhals.exceptions import ColumnNotFoundError, InvalidOperationError

import narwhals as nw

if TYPE_CHECKING:
    from pathlib import Path


def frame(data: dict[str, Any]) -> nw.LazyFrame[Any]:
    return nw.from_native(daft.from_pydict(data))


def to_dict(df: nw.LazyFrame[Any]) -> dict[str, list[Any]]:
    return df.to_native().to_pydict()


@pytest.mark.parametrize("how", ["vertical", "diagonal"])
def test_concat_keeps_duplicates_and_order(how: Any) -> None:
    df = frame({"a": [1, 1, 2]})
    assert to_dict(nw.concat([df, df, df], how=how)) == {"a": [1, 1, 2] * 3}


@pytest.mark.parametrize("how", ["vertical", "diagonal"])
def test_concat_many_frames(how: Any) -> None:
    # A left-deep plan overflows the stack in Daft.
    result = nw.concat([frame({"a": [i]}) for i in range(500)], how=how)
    assert to_dict(result) == {"a": list(range(500))}


def test_sink_parquet_overwrites_single_file(tmp_path: Path) -> None:
    path = tmp_path / "foo.parquet"
    sibling = tmp_path / "bar.parquet"
    sibling.write_text("untouched", encoding="utf-8")
    frame({"a": [1, 2]}).sink_parquet(path)
    frame({"a": [3]}).sink_parquet(path)
    assert path.is_file()
    assert daft.read_parquet(str(path)).to_pydict() == {"a": [3]}
    assert sibling.read_text(encoding="utf-8") == "untouched"


def test_sink_parquet_refuses_directory(tmp_path: Path) -> None:
    existing = tmp_path / "existing.txt"
    existing.write_text("untouched", encoding="utf-8")
    with pytest.raises(IsADirectoryError):
        frame({"a": [1]}).sink_parquet(tmp_path)
    assert existing.read_text(encoding="utf-8") == "untouched"


@pytest.mark.parametrize("method", ["min", "max", "dense", "ordinal"])
def test_rank_dtype(method: Any) -> None:
    df = frame(
        {"i": [0, 1, 2], "g": [1, 1, 1], "s": ["b", "a", None], "a": [5, 3, None]}
    )
    rank = nw.col("s", "a").rank(method).over("g")
    result = df.select("i", rank).sort("i")
    schema = result.collect_schema()
    assert schema["s"] == nw.UInt64
    assert schema["a"] == nw.UInt64
    assert to_dict(result) == {"i": [0, 1, 2], "s": [2, 1, None], "a": [2, 1, None]}


@pytest.mark.parametrize(("keep", "expected"), [("first", 1), ("last", 2)])
def test_unique_order_by_str(keep: Any, expected: int) -> None:
    df = frame({"group": [1, 1], "idx": [2, 1]})
    result = df.unique("group", keep=keep, order_by="idx")
    assert to_dict(result) == {"group": [1], "idx": [expected]}


def test_counts_empty() -> None:
    df = frame({"a": [1, 2]}).filter(nw.col("a") > 5)
    a = nw.col("a")
    result = df.select(
        count=a.count(), n_unique=a.n_unique(), null_count=a.null_count()
    )
    assert to_dict(result) == {"count": [0], "n_unique": [0], "null_count": [0]}


def test_counts_over() -> None:
    df = frame({"i": [0, 1, 2], "g": [1, 1, 2], "a": [1, None, 3]})
    a = nw.col("a")
    expected = {
        "i": [0, 1, 2],
        "count": [1, 1, 1],
        "n_unique": [2, 2, 1],
        "null_count": [1, 1, 0],
        "count_all": [2, 2, 2],
    }
    result = df.select(
        "i",
        count=a.count().over("g"),
        n_unique=a.n_unique().over("g"),
        null_count=a.null_count().over("g"),
        count_all=a.count(),
    )
    assert to_dict(result.sort("i")) == expected


@pytest.mark.parametrize(
    ("dtype", "expected_dtype", "value"),
    [
        (nw.Int8, nw.Int64, 100),
        (nw.UInt8, nw.UInt64, 200),
        (nw.Int64, nw.Int64, 2**61 + 1),
        (nw.UInt64, nw.UInt64, 2**61 + 1),
        (nw.Float32, nw.Float32, 1.5),
        (nw.Float64, nw.Float64, 1.5),
    ],
)
def test_sum_horizontal_dtype(dtype: Any, expected_dtype: Any, value: float) -> None:
    df = frame({"a": [value, None, 1], "b": [value, None, None]})
    df = df.with_columns(nw.all().cast(dtype))
    result = df.select(x=nw.sum_horizontal("a", "b"))
    assert result.collect_schema()["x"] == expected_dtype
    assert to_dict(result) == {"x": [value * 2, 0, 1]}


@pytest.mark.parametrize("dtype", [nw.Int8, nw.UInt64, nw.Float32, nw.Float64])
def test_mean_horizontal(dtype: Any) -> None:
    df = frame({"a": [100, None, 1, 3], "b": [100, None, None, 4]})
    df = df.with_columns(nw.all().cast(dtype))
    result = df.select(x=nw.mean_horizontal("a", "b"))
    assert result.collect_schema()["x"] == nw.Float64
    assert to_dict(result) == {"x": [100.0, None, 1.0, 3.5]}


def test_mean_horizontal_decimal() -> None:
    df = frame({"a": [Decimal("1.5"), None], "b": [Decimal("2.5"), None]})
    result = df.select(x=nw.mean_horizontal("a", "b"))
    assert to_dict(result) == {"x": [Decimal(2), None]}


@pytest.mark.parametrize("func", [nw.sum_horizontal, nw.mean_horizontal])
def test_horizontal_non_numeric(func: Any) -> None:
    with pytest.raises(InvalidOperationError):
        frame({"a": ["1"], "b": ["2"]}).select(func("a", "b"))


def test_len_parquet_reads_only_metadata(tmp_path: Path) -> None:
    path = tmp_path / "foo.parquet"
    frame({"a": [1, None, 3], "b": [1, 2, 3]}).sink_parquet(path)
    df = nw.from_native(daft.read_parquet(str(path)))
    result = df.select(n=nw.len())
    plan = StringIO()
    result.to_native().explain(show_all=True, file=plan)
    # With a pushed down count, all that's left is summing the counts of each file.
    optimized = plan.getvalue().split("== Optimized Logical Plan ==")[1]
    assert "Aggregation: sum(" in optimized
    assert to_dict(result) == {"n": [3]}
    assert to_dict(df.select(nw.col("a").count())) == {"a": [2]}
    assert to_dict(df.filter(nw.col("b") > 1).select(nw.len())) == {"len": [2]}


def test_dtype_dependent_expr_on_aggregations() -> None:
    df = frame({"g": [1, 1, 2], "a": [5, 2, 7]})
    a = nw.col("a")
    exprs = {
        "floordiv": a.sum() // 2,
        "mod": a.sum() % 4,
        "sum_h": nw.sum_horizontal(a.min(), a.max()),
    }
    assert to_dict(df.select(**exprs)) == {"floordiv": [7], "mod": [2], "sum_h": [9]}
    assert to_dict(df.group_by("g").agg(**exprs).sort("g")) == {
        "g": [1, 2],
        "floordiv": [3, 3],
        "mod": [3, 3],
        "sum_h": [7, 14],
    }


def test_missing_column_in_dtype_dependent_expr() -> None:
    df = frame({"a": [1.0]})
    for expr in (nw.col("b").is_nan(), nw.col("b") // 2, nw.sum_horizontal("a", "b")):
        with pytest.raises(ColumnNotFoundError):
            df.select(expr)
