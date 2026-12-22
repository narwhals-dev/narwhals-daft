from __future__ import annotations

import operator
import warnings
from functools import reduce
from typing import TYPE_CHECKING, Any

import daft
import daft.functions as F
from daft import Window
from narwhals._expression_parsing import (
    combine_alias_output_names,
    combine_evaluate_output_names,
    evaluate_output_names_and_aliases,
)
from narwhals._utils import Implementation, check_column_names_are_unique
from narwhals.compliant import CompliantNamespace

from narwhals_daft.dataframe import DaftLazyFrame
from narwhals_daft.expr import DaftExpr
from narwhals_daft.selectors import DaftSelectorNamespace
from narwhals_daft.utils import (
    concat_balanced,
    ensure_path_source,
    lit,
    narwhals_to_native_dtype,
    validate_separator,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from daft import DataFrame, Expression
    from narwhals._utils import Version
    from narwhals.dtypes import DType
    from narwhals.typing import ConcatMethod, CorrelationMethod, NormalizedSource
    from typing_extensions import TypeIs

    from narwhals_daft.expr import WindowInputs


_F64 = daft.DataType.float64()
_STRING = daft.DataType.string()


class DaftNamespace(CompliantNamespace[DaftLazyFrame, DaftExpr]):
    _implementation: Implementation = Implementation.UNKNOWN

    def __init__(self, *, version: Version) -> None:
        self._version = version

    def is_native(self, native_object: object) -> TypeIs[DataFrame]:
        return isinstance(native_object, daft.DataFrame)

    def from_native(self, native_object: daft.DataFrame) -> DaftLazyFrame:
        return DaftLazyFrame(native_object, version=self._version)

    @property
    def selectors(self) -> DaftSelectorNamespace:
        return DaftSelectorNamespace.from_namespace(self)

    @property
    def _expr(self) -> type[DaftExpr]:
        return DaftExpr

    @property
    def _lazyframe(self) -> type[DaftLazyFrame]:
        return DaftLazyFrame

    def lit(self, value: Any, dtype: DType | type[DType] | None) -> DaftExpr:
        # Daft turns a tuple into a struct, Polars into a list.
        value = _tuples_to_lists(value)

        def func(_df: DaftLazyFrame) -> list[Expression]:
            if dtype is not None:
                return [lit(value).cast(narwhals_to_native_dtype(dtype, self._version))]
            return [lit(value)]

        def window_func(
            df: DaftLazyFrame, _window_inputs: WindowInputs
        ) -> list[Expression]:
            return func(df)

        return DaftExpr(
            func,
            window_func,
            evaluate_output_names=lambda _df: ["literal"],
            alias_output_names=None,
            version=self._version,
        )

    def concat(
        self, items: Iterable[DaftLazyFrame], *, how: ConcatMethod
    ) -> DaftLazyFrame:
        list_items = list(items)
        native_items = [item._native_frame for item in list_items]
        first = list_items[0]
        if how == "diagonal":
            return first._with_native(
                concat_balanced(daft.DataFrame.union_all_by_name, native_items)
            )
        schema = first.schema
        if how == "vertical" and not all(x.schema == schema for x in list_items[1:]):
            msg = "inputs should all have the same schema"
            raise TypeError(msg)
        # `union` drops duplicate rows, `concat` keeps them.
        return first._with_native(concat_balanced(daft.DataFrame.concat, native_items))

    def all_horizontal(self, *exprs: DaftExpr, ignore_nulls: bool) -> DaftExpr:
        def func(cols: Iterable[Expression]) -> Expression:
            it = (F.coalesce(col, lit(True)) for col in cols) if ignore_nulls else cols
            return reduce(operator.and_, it)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def any_horizontal(self, *exprs: DaftExpr, ignore_nulls: bool) -> DaftExpr:
        def func(cols: Iterable[Expression]) -> Expression:
            it = (F.coalesce(col, lit(False)) for col in cols) if ignore_nulls else cols
            return reduce(operator.or_, it)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def sum_horizontal(self, *exprs: DaftExpr) -> DaftExpr:
        def func(df: DaftLazyFrame, cols: Sequence[Expression]) -> Expression:
            return _sum_columns(cols, df._native_dtype(F.columns_sum(*cols)))

        return self._expr._from_elementwise_horizontal_op_frame(func, *exprs)

    def max_horizontal(self, *exprs: DaftExpr) -> DaftExpr:
        def func(cols: Iterable[Expression]) -> Expression:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*`daft\\.list_` is deprecated",
                    category=DeprecationWarning,
                )
                return daft.functions.columns_max(*cols)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def min_horizontal(self, *exprs: DaftExpr) -> DaftExpr:
        def func(cols: Iterable[Expression]) -> Expression:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*`daft\\.list_` is deprecated",
                    category=DeprecationWarning,
                )
                return daft.functions.columns_min(*cols)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def mean_horizontal(self, *exprs: DaftExpr) -> DaftExpr:
        def func(df: DaftLazyFrame, cols: Sequence[Expression]) -> Expression:
            mean = F.columns_mean(*cols)
            dtype = df._native_dtype(mean)
            if dtype != _F64:
                # Adding up decimals can exceed the maximum precision.
                return mean
            uint64 = daft.DataType.uint64()
            count = reduce(operator.add, (col.not_null().cast(uint64) for col in cols))
            # Null out a zero count, so that the mean of only nulls is null.
            divisor = F.when(count > lit(0), count)
            return _sum_columns(cols, dtype) / divisor

        return self._expr._from_elementwise_horizontal_op_frame(func, *exprs)

    def len(self) -> DaftExpr:
        def func(_df: DaftLazyFrame) -> list[Expression]:
            if not _df.columns:  # pragma: no cover
                msg = "Cannot use `nw.len()` on Daft DataFrame with zero columns"
                raise ValueError(msg)
            return [daft.col(_df.columns[0]).count(mode="all")]

        return DaftExpr(
            call=func,
            evaluate_output_names=lambda _df: ["len"],
            alias_output_names=None,
            version=self._version,
        )

    def when_then(
        self, predicate: DaftExpr, then: DaftExpr, otherwise: DaftExpr | None = None
    ) -> DaftExpr:
        def func(cols: list[Expression]) -> Expression:
            return F.when(cols[1], cols[0])

        def func_with_otherwise(cols: list[Expression]) -> Expression:
            # A null predicate must fall through to `otherwise`, Daft yields null.
            return F.when(cols[1].fill_null(lit(False)), cols[0]).otherwise(cols[2])

        if otherwise is None:
            return self._expr._from_elementwise_horizontal_op(func, then, predicate)
        return self._expr._from_elementwise_horizontal_op(
            func_with_otherwise, then, predicate, otherwise
        )

    def coalesce(self, *exprs: DaftExpr) -> DaftExpr:
        def func(cols: Iterable[Expression]) -> Expression:
            return daft.functions.coalesce(*cols)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def list(self, *exprs: DaftExpr) -> DaftExpr:
        def func(cols: Iterable[Expression]) -> Expression:
            return F.to_list(*cols)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def scan_csv(
        self, source: NormalizedSource, *, separator: str = ",", **kwds: Any
    ) -> DaftLazyFrame:
        validate_separator(separator, kwds)
        path = ensure_path_source(source)
        return self.from_native(daft.read_csv(path, delimiter=separator, **kwds))

    def scan_parquet(self, source: NormalizedSource, **kwds: Any) -> DaftLazyFrame:
        path = ensure_path_source(source)
        return self.from_native(daft.read_parquet(path, **kwds))

    def concat_str(
        self, *exprs: DaftExpr, separator: str, ignore_nulls: bool
    ) -> DaftExpr:
        def func(cols: list[Expression]) -> Expression:
            result = F.concat_ws(separator, *(col.cast(_STRING) for col in cols))
            if ignore_nulls:
                # `concat_ws` yields null when every input is null, Polars "".
                return result.fill_null("")
            null_mask = reduce(operator.or_, (col.is_null() for col in cols))
            return F.when(~null_mask, result)

        return self._expr._from_elementwise_horizontal_op(func, *exprs)

    def _pairwise_variances_and_covariance(
        self,
        df: DaftLazyFrame,
        a: DaftExpr,
        b: DaftExpr,
        *,
        ddof: int,
        window: Window | None,
    ) -> tuple[Expression, Expression, Expression]:
        """Variances of `a` and `b`, and their covariance, over the rows where both are non-null.

        NOTE: Daft has no covariance or correlation aggregates and does not allow
        nesting aggregations (or window functions), which rules out a centred
        two-pass computation. The covariance is instead recovered from Daft's
        native variance kernel through the polarisation identity
        `2 * cov(a, b) = var(a + b) - var(a) - var(b)`, which holds for any common
        `ddof`. Daft's variance is itself a single-pass computation, so like
        `Expr.var`/`Expr.std` this loses precision when the mean is much larger
        than the spread (e.g. `var([1e9 + 1, 1e9 + 2, 1e9 + 3])` evaluates to 0).
        """
        a_ = df._evaluate_single_output_expr(a)
        b_ = df._evaluate_single_output_expr(b)
        valid = a_.not_null() & b_.not_null()
        a_ = F.when(valid, a_).otherwise(lit(None)).cast(_F64)
        b_ = F.when(valid, b_).otherwise(lit(None)).cast(_F64)
        var_a, var_b, var_ab = (F.var(expr, ddof) for expr in (a_, b_, a_ + b_))
        if window is not None:
            var_a, var_b, var_ab = (var.over(window) for var in (var_a, var_b, var_ab))
        return var_a, var_b, (var_ab - var_a - var_b) / lit(2.0)

    def _corr_cov(
        self,
        a: DaftExpr,
        b: DaftExpr,
        func: Callable[[DaftLazyFrame, Window | None], Expression],
    ) -> DaftExpr:
        def call(df: DaftLazyFrame) -> list[Expression]:
            return [func(df, None)]

        def window_function(
            df: DaftLazyFrame, inputs: WindowInputs
        ) -> list[Expression]:
            assert not inputs.order_by  # noqa: S101
            window = Window().partition_by(*(inputs.partition_by or [lit(1)]))
            return [func(df, window)]

        return self._expr(
            call,
            window_function,
            evaluate_output_names=combine_evaluate_output_names(a, b),
            alias_output_names=combine_alias_output_names(a, b),
            version=self._version,
        )

    def corr(self, a: DaftExpr, b: DaftExpr, *, method: CorrelationMethod) -> DaftExpr:
        if method != "pearson":
            msg = "Only 'pearson' correlation is supported for Daft."
            raise NotImplementedError(msg)

        def corr(df: DaftLazyFrame, window: Window | None) -> Expression:
            var_a, var_b, cov_ab = self._pairwise_variances_and_covariance(
                df, a, b, ddof=0, window=window
            )
            # Undefined when either variance is zero. Check each variance on its own:
            # Daft's variance of a constant column can be slightly negative, and two
            # negative variances would give a positive product. A null variance (no
            # valid pairs) must also reach `otherwise`, which Daft's `when` skips for
            # a null predicate. NaN inputs still propagate (Daft orders NaN above all).
            defined = ((var_a > lit(0.0)) & (var_b > lit(0.0))).fill_null(False)
            return F.when(defined, cov_ab / (var_a * var_b).sqrt()).otherwise(
                lit(float("nan"))
            )

        return self._corr_cov(a, b, corr)

    def cov(self, a: DaftExpr, b: DaftExpr, *, ddof: int) -> DaftExpr:
        def cov(df: DaftLazyFrame, window: Window | None) -> Expression:
            _, _, cov_ab = self._pairwise_variances_and_covariance(
                df, a, b, ddof=ddof, window=window
            )
            # `var` is already null when there are no more than `ddof` valid pairs.
            return cov_ab

        return self._corr_cov(a, b, cov)

    def struct(self, *exprs: DaftExpr) -> DaftExpr:
        def func(df: DaftLazyFrame) -> list[Expression]:
            names_and_fields = [
                (alias, native_expr)
                for expr in exprs
                for native_expr, _, alias in zip(
                    expr(df),
                    *evaluate_output_names_and_aliases(expr, df, []),
                    strict=True,
                )
            ]
            # Daft silently keeps the last field for a repeated name, Polars raises.
            check_column_names_are_unique([name for name, _ in names_and_fields])
            return [
                F.to_struct(*(field.alias(name) for name, field in names_and_fields))
            ]

        return self._expr(
            func,
            evaluate_output_names=combine_evaluate_output_names(*exprs),
            alias_output_names=combine_alias_output_names(*exprs),
            version=self._version,
        )


def _sum_columns(cols: Sequence[Expression], dtype: daft.DataType) -> Expression:
    """Sum `cols` per row in `dtype`, skipping nulls.

    `columns_sum` and `columns_mean` build a list per row, which is several times slower
    than adding the columns. We only use them to find the (promoted) `dtype`.
    """
    zero = lit(0).cast(dtype)
    return reduce(operator.add, (F.coalesce(col.cast(dtype), zero) for col in cols))


def _tuples_to_lists(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_tuples_to_lists(v) for v in value]
    if isinstance(value, dict):
        return {k: _tuples_to_lists(v) for k, v in value.items()}
    return value
