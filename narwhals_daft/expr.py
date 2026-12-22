from __future__ import annotations

import operator as op
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import daft.functions as F
from daft import DataType, Window, col, lit
from narwhals._expression_parsing import (
    combine_alias_output_names,
    combine_evaluate_output_names,
)
from narwhals._utils import Implementation, not_implemented
from narwhals.compliant import CompliantExpr
from narwhals.exceptions import InvalidOperationError

from narwhals_daft.expr_dt import ExprDateTimeNamesSpace
from narwhals_daft.expr_list import ExprListNamespace
from narwhals_daft.expr_name import ExprNameNamespace
from narwhals_daft.expr_str import ExprStringNamespace
from narwhals_daft.utils import evaluate_literal, extend_bool, narwhals_to_native_dtype

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from daft import Expression
    from daft.daft import PyWindowBoundary
    from narwhals._utils import Version, _LimitedContext
    from narwhals.dtypes import DType
    from narwhals.typing import RankMethod, RollingInterpolationMethod
    from typing_extensions import TypeIs

    from narwhals_daft.dataframe import DaftLazyFrame
    from narwhals_daft.namespace import DaftNamespace

    AggFunction: TypeAlias = Callable[
        [Expression, Callable[[Expression], Expression]], Expression
    ]
    WindowFunction: TypeAlias = Callable[
        [DaftLazyFrame, "WindowInputs"], Sequence[Expression]
    ]
    AliasNames: TypeAlias = Callable[[Sequence[str]], Sequence[str]]
    EvalNames: TypeAlias = Callable[[DaftLazyFrame], Sequence[str]]


class WindowInputs:
    __slots__ = ("order_by", "partition_by")

    def __init__(
        self, partition_by: Sequence[str | Expression], order_by: Sequence[str]
    ) -> None:
        self.partition_by = partition_by
        self.order_by = order_by


class DaftExpr(CompliantExpr["DaftLazyFrame", "Expression"]):
    _implementation = Implementation.UNKNOWN

    def __init__(
        self,
        call: Callable[[DaftLazyFrame], Sequence[Expression]],
        window_function: WindowFunction | None = None,
        *,
        evaluate_output_names: EvalNames,
        alias_output_names: AliasNames | None,
        version: Version,
    ) -> None:
        self._call = call
        self._evaluate_output_names = evaluate_output_names
        self._alias_output_names = alias_output_names
        self._version = version
        self._window_function: WindowFunction | None = window_function

    def _partition_by(self, *cols: Expression | str) -> Window:
        """Wraps `Window().partitionBy`, with default and `WindowInputs` handling."""
        return Window().partition_by(*cols or [lit(1)])

    def _window_expression(
        self,
        expr: Expression,
        partition_by: Sequence[str | Expression] = (),
        order_by: Sequence[str | Expression] = (),
        rows_start: int | PyWindowBoundary | None = None,
        rows_end: int | PyWindowBoundary | None = None,
        *,
        descending: list[bool] | None = None,
        nulls_first: list[bool] | None = None,
    ) -> Expression:
        window = self._partition_by(*partition_by)
        if order_by:
            window = window.order_by(
                *order_by,
                desc=descending or [False] * len(order_by),
                nulls_first=nulls_first or [True] * len(order_by),
            )
        if rows_start is not None and rows_end is not None:
            window = window.rows_between(rows_start, rows_end)
        elif rows_end is not None:
            window = window.rows_between(Window.unbounded_preceding, rows_end)
        elif rows_start is not None:  # pragma: no cover
            window = window.rows_between(rows_start, Window.unbounded_following)
        return expr.over(window)

    def _is_multi_output_unnamed(self) -> bool:
        """Return `True` for multi-output aggregations without names.

        For example, column `'a'` only appears in the output as a grouping key:

            df.group_by('a').agg(nw.all().sum())

        It does not get included in:

            nw.all().sum().
        """
        return self._metadata.expansion_kind.is_multi_unnamed()

    @property
    def window_function(self) -> WindowFunction:
        def default_window_func(
            df: DaftLazyFrame, inputs: WindowInputs
        ) -> Sequence[Expression]:
            assert not inputs.order_by  # noqa: S101
            return [
                self._window_expression(expr, inputs.partition_by) for expr in self(df)
            ]

        return self._window_function or default_window_func

    def _cum_window_func(
        self, func_name: Literal["sum", "max", "min", "product"], *, reverse: bool
    ) -> WindowFunction:
        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            descending = list(extend_bool(reverse, len(inputs.order_by)))
            nulls_first = list(extend_bool(not reverse, len(inputs.order_by)))
            return [
                F.when(
                    ~F.is_null(expr),
                    self._window_expression(
                        getattr(F, func_name)(expr),
                        inputs.partition_by,
                        inputs.order_by,
                        descending=descending,
                        nulls_first=nulls_first,
                        rows_end=0,
                    ),
                )
                for expr in self(df)
            ]

        return func

    def _rolling_window_func(
        self,
        func_name: Literal["sum", "mean", "std", "var"],
        window_size: int,
        min_samples: int,
        ddof: int = 1,
        *,
        center: bool,
    ) -> WindowFunction:
        if center:
            half = (window_size - 1) // 2
            remainder = (window_size - 1) % 2
            start = -(half + remainder)
            end = half
        else:
            start = -(window_size - 1)
            end = 0

        def agg(expr: Expression) -> Expression:
            if func_name == "std":
                return expr.stddev(ddof=ddof)
            if func_name == "var":
                return expr.var(ddof=ddof)
            return getattr(F, func_name)(expr)

        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            window_kwargs: Any = {
                "partition_by": inputs.partition_by,
                "order_by": inputs.order_by,
                "rows_start": start,
                "rows_end": end,
            }
            return [
                F.when(
                    self._window_expression(expr.count(), **window_kwargs)
                    >= lit(min_samples),
                    self._window_expression(agg(expr), **window_kwargs),
                )
                for expr in self(df)
            ]

        return func

    def broadcast(self) -> DaftExpr:
        return self.over([lit(1)], [])

    def __call__(self, df: DaftLazyFrame) -> Sequence[Expression]:
        return self._call(df)

    def __narwhals_expr__(self) -> None: ...

    def __narwhals_namespace__(self) -> DaftNamespace:  # pragma: no cover
        # Unused, just for compatibility with PandasLikeExpr
        from narwhals_daft.namespace import DaftNamespace

        return DaftNamespace(version=self._version)

    @classmethod
    def _alias_native(cls, expr: Expression, name: str) -> Expression:
        return expr.alias(name)

    def alias(self, name: str) -> DaftExpr:
        def fn(names: Sequence[str]) -> Sequence[str]:
            if len(names) != 1:
                msg = (
                    f"Expected function with single output, found output names: {names}"
                )
                raise ValueError(msg)
            return [name]

        return self._with_alias_output_names(fn)

    @classmethod
    def from_column_names(
        cls: type[DaftExpr],
        evaluate_column_names: EvalNames,
        /,
        *,
        context: _LimitedContext,
    ) -> DaftExpr:
        def func(df: DaftLazyFrame) -> list[Expression]:
            return [col(col_name) for col_name in evaluate_column_names(df)]

        return cls(
            func,
            evaluate_output_names=evaluate_column_names,
            alias_output_names=None,
            version=context._version,
        )

    @classmethod
    def from_column_indices(
        cls: type[DaftExpr], *column_indices: int, context: _LimitedContext
    ) -> DaftExpr:
        def func(df: DaftLazyFrame) -> list[Expression]:
            columns = df.columns
            return [col(columns[i]) for i in column_indices]

        return cls(
            func,
            evaluate_output_names=lambda df: [df.columns[i] for i in column_indices],
            alias_output_names=None,
            version=context._version,
        )

    @classmethod
    def _from_elementwise_horizontal_op(
        cls, func: Callable[[list[Expression]], Expression], *exprs: DaftExpr
    ) -> DaftExpr:
        return cls._from_elementwise_horizontal_op_frame(
            lambda _df, cols: func(cols), *exprs
        )

    @classmethod
    def _from_elementwise_horizontal_op_frame(
        cls,
        func: Callable[[DaftLazyFrame, list[Expression]], Expression],
        *exprs: DaftExpr,
    ) -> DaftExpr:
        """Like `_from_elementwise_horizontal_op`, but `func` also receives the frame."""

        def call(df: DaftLazyFrame) -> Sequence[Expression]:
            return [func(df, [e for expr in exprs for e in expr(df)])]

        def window_function(
            df: DaftLazyFrame, window_inputs: WindowInputs
        ) -> Sequence[Expression]:
            lst = [e for expr in exprs for e in expr.window_function(df, window_inputs)]
            return [func(df, lst)]

        context = exprs[0]
        return cls(
            call,
            window_function=window_function,
            evaluate_output_names=combine_evaluate_output_names(*exprs),
            alias_output_names=combine_alias_output_names(*exprs),
            version=context._version,
        )

    def _callable_to_eval_series(
        self, call: Callable[..., Expression], /, **expressifiable_args: DaftExpr
    ) -> Callable[[DaftLazyFrame], Sequence[Expression]]:
        def func(df: DaftLazyFrame) -> list[Expression]:
            native_series_list = self(df)
            other_native_series = {
                key: df._evaluate_single_output_expr(value)
                for key, value in expressifiable_args.items()
            }
            return [
                call(native_series, **other_native_series)
                for native_series in native_series_list
            ]

        return func

    def _push_down_window_function(
        self, call: Callable[..., Expression], /, **expressifiable_args: DaftExpr
    ) -> WindowFunction:
        def window_f(
            df: DaftLazyFrame, window_inputs: WindowInputs
        ) -> Sequence[Expression]:
            # If a function `f` is elementwise, and `g` is another function, then
            # - `f(g) over (window)`
            # - `f(g over (window))
            # are equivalent.
            # Make sure to only use with if `call` is elementwise!
            native_series_list = self.window_function(df, window_inputs)
            other_native_series = {
                key: df._evaluate_window_expr(value, window_inputs)
                for key, value in expressifiable_args.items()
            }
            return [
                call(native_series, **other_native_series)
                for native_series in native_series_list
            ]

        return window_f

    def _with_callable(
        self,
        call: Callable[..., Expression],
        window_func: WindowFunction | None = None,
        /,
        **expressifiable_args: DaftExpr,
    ) -> DaftExpr:
        return self.__class__(
            self._callable_to_eval_series(call, **expressifiable_args),
            window_func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def _with_elementwise(
        self, call: Callable[..., Expression], /, **expressifiable_args: DaftExpr
    ) -> DaftExpr:
        return self.__class__(
            self._callable_to_eval_series(call, **expressifiable_args),
            self._push_down_window_function(call, **expressifiable_args),
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def _with_elementwise_frame(
        self, call: Callable[[DaftLazyFrame, Expression], Expression], /
    ) -> DaftExpr:
        """Like `_with_elementwise`, but `call` also receives the frame.

        Useful when building the native expression needs the frame's schema.
        """

        def func(df: DaftLazyFrame) -> list[Expression]:
            return [call(df, expr) for expr in self(df)]

        def window_function(
            df: DaftLazyFrame, window_inputs: WindowInputs
        ) -> list[Expression]:
            return [call(df, expr) for expr in self.window_function(df, window_inputs)]

        return self.__class__(
            func,
            window_function,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def _with_callable_frame(
        self, call: Callable[[DaftLazyFrame, Expression], Expression], /
    ) -> DaftExpr:
        """Like `_with_callable`, but `call` also receives the frame."""

        def func(df: DaftLazyFrame) -> list[Expression]:
            return [call(df, expr) for expr in self(df)]

        return self.__class__(
            func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def _with_binary(self, op: Callable[..., Expression], other: DaftExpr) -> DaftExpr:
        return self.__class__(
            self._callable_to_eval_series(op, other=other),
            self._push_down_window_function(op, other=other),
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def _with_binary_frame(
        self,
        op: Callable[[DaftLazyFrame, Expression, Expression], Expression],
        other: DaftExpr,
    ) -> DaftExpr:
        """Like `_with_binary`, but `op` also receives the frame."""

        def func(df: DaftLazyFrame) -> list[Expression]:
            other_native = df._evaluate_single_output_expr(other)
            return [op(df, expr, other_native) for expr in self(df)]

        def window_function(
            df: DaftLazyFrame, window_inputs: WindowInputs
        ) -> list[Expression]:
            other_native = df._evaluate_window_expr(other, window_inputs)
            return [
                op(df, expr, other_native)
                for expr in self.window_function(df, window_inputs)
            ]

        return self.__class__(
            func,
            window_function,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def _with_composite_agg(self, agg: AggFunction, /) -> DaftExpr:
        """Create an expression derived from one or more aggregations.

        Daft only accepts a bare aggregation inside `over`, not an expression derived
        from it. `agg` therefore receives an `over` function next to the native
        expression, which it must apply to each individual aggregation.
        """

        def func(expr: Expression) -> Expression:
            return agg(expr, lambda e: e)

        def window_func(
            df: DaftLazyFrame, inputs: WindowInputs
        ) -> Sequence[Expression]:
            assert not inputs.order_by  # noqa: S101

            def over(expr: Expression) -> Expression:
                return self._window_expression(expr, inputs.partition_by)

            return [agg(expr, over) for expr in self(df)]

        return self._with_callable(func, window_func)

    def _with_alias_output_names(self, func: AliasNames | None, /) -> DaftExpr:
        current_alias_output_names = self._alias_output_names
        alias_output_names = (
            None
            if func is None
            else func
            if current_alias_output_names is None
            else lambda output_names: func(current_alias_output_names(output_names))
        )
        return type(self)(
            self._call,
            self._window_function,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=alias_output_names,
            version=self._version,
        )

    def __and__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr & other, other=other)

    def __or__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr | other, other=other)

    def __xor__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr ^ other, other=other)

    def __invert__(self) -> DaftExpr:
        invert = cast("Callable[..., Expression]", op.invert)
        return self._with_elementwise(invert)

    def __neg__(self) -> DaftExpr:
        return self._with_elementwise(F.negate)

    def __add__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr + other, other)

    def __sub__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr - other, other)

    def __rsub__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: other - expr, other).alias(
            "literal"
        )

    def __mul__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr * other, other)

    def __truediv__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr / other, other)

    def __rtruediv__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: other / expr, other).alias(
            "literal"
        )

    def __floordiv__(self, other: DaftExpr) -> DaftExpr:
        value = _literal_value(other)
        return self._with_binary_frame(
            lambda df, expr, other: _floordiv(df, expr, other, divisor_value=value),
            other,
        )

    def __rfloordiv__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary_frame(
            lambda df, expr, other: _floordiv(df, other, expr), other
        ).alias("literal")

    def __mod__(self, other: DaftExpr) -> DaftExpr:
        value = _literal_value(other)
        return self._with_binary_frame(
            lambda df, expr, other: _mod(df, expr, other, divisor_value=value), other
        )

    def __rmod__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary_frame(
            lambda df, expr, other: _mod(df, other, expr), other
        ).alias("literal")

    def __pow__(self, other: DaftExpr) -> DaftExpr:
        return self._with_elementwise(F.pow, expr=other)

    def __rpow__(self, other: DaftExpr) -> DaftExpr:
        if other._metadata.is_literal:
            other_lit = evaluate_literal(other)
            return self._with_callable(lambda expr: other_lit**expr).alias("literal")
        msg = "`__rpow__` with non-literal input is not yet supported"
        raise NotImplementedError(msg)

    def __gt__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr > other, other)

    def __ge__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr >= other, other)

    def __lt__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr < other, other)

    def __le__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr <= other, other)

    def __eq__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr == other, other)

    def __ne__(self, other: DaftExpr) -> DaftExpr:
        return self._with_binary(lambda expr, other: expr != other, other)

    def over(
        self, partition_by: Sequence[str | Expression], order_by: Sequence[str]
    ) -> DaftExpr:
        def func(df: DaftLazyFrame) -> Sequence[Expression]:
            return self.window_function(df, WindowInputs(partition_by, order_by))

        return self.__class__(
            func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def all(self) -> DaftExpr:
        return self._with_composite_agg(
            lambda expr, over: F.coalesce(over(expr.bool_and()), lit(True))
        )

    def any(self) -> DaftExpr:
        return self._with_composite_agg(
            lambda expr, over: F.coalesce(over(expr.bool_or()), lit(False))
        )

    def cast(self, dtype: DType | type[DType]) -> DaftExpr:
        def func(expr: Expression) -> Expression:
            native_dtype = narwhals_to_native_dtype(dtype, self._version)
            return expr.cast(native_dtype)

        def window_func(df: DaftLazyFrame, inputs: WindowInputs) -> list[Expression]:
            native_dtype = narwhals_to_native_dtype(dtype, self._version)
            return [
                expr.cast(native_dtype) for expr in self.window_function(df, inputs)
            ]

        return self._with_callable(func, window_func)

    def count(self) -> DaftExpr:
        return self._with_callable(lambda _input: _input.count("valid"))

    def abs(self) -> DaftExpr:
        return self._with_elementwise(lambda _input: _input.abs())

    def mean(self) -> DaftExpr:
        return self._with_callable(lambda _input: _input.mean())

    def clip(self, lower_bound: DaftExpr, upper_bound: DaftExpr) -> DaftExpr:
        return self._with_elementwise(
            lambda expr, lower_bound, upper_bound: expr.clip(lower_bound, upper_bound),
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )

    def clip_lower(self, lower_bound: DaftExpr) -> DaftExpr:
        return self._with_elementwise(
            lambda expr, lower_bound: expr.clip(lower_bound), lower_bound=lower_bound
        )

    def clip_upper(self, upper_bound: DaftExpr) -> DaftExpr:
        return self._with_elementwise(
            lambda expr, upper_bound: expr.clip(max=upper_bound),
            upper_bound=upper_bound,
        )

    def sum(self) -> DaftExpr:
        return self._with_composite_agg(
            lambda expr, over: F.coalesce(over(expr.sum()), lit(0))
        )

    def n_unique(self) -> DaftExpr:
        # `count_distinct` ignores nulls, Polars counts them as one distinct value.
        return self._with_composite_agg(
            lambda expr, over: (
                over(expr.count_distinct())
                + (over(expr.count("null")) > lit(0)).cast(DataType.uint64())
            )
        )

    def len(self) -> DaftExpr:
        return self._with_callable(lambda _input: _input.count("all"))

    def std(self, ddof: int) -> DaftExpr:
        return self._with_callable(lambda expr: expr.stddev(ddof=ddof))

    def var(self, ddof: int) -> DaftExpr:
        return self._with_callable(lambda expr: expr.var(ddof=ddof))

    def max(self) -> DaftExpr:
        return self._with_callable(lambda _input: _input.max())

    def min(self) -> DaftExpr:
        return self._with_callable(lambda _input: _input.min())

    def null_count(self) -> DaftExpr:
        return self._with_callable(lambda _input: _input.count("null"))

    def is_null(self) -> DaftExpr:
        return self._with_elementwise(lambda _input: _input.is_null())

    def is_nan(self) -> DaftExpr:
        def func(df: DaftLazyFrame, expr: Expression) -> Expression:
            # Daft's `is_nan` only accepts floats, integers can never be NaN.
            if df._native_dtype(expr).is_integer():
                return F.when(expr.not_null(), lit(False))
            return F.is_nan(expr)

        return self._with_elementwise_frame(func)

    def is_finite(self) -> DaftExpr:
        return self._with_elementwise(
            lambda _input: (_input > float("-inf")) & (_input < float("inf"))
        )

    def is_in(self, other: Sequence[Any]) -> DaftExpr:
        # Polars never matches a null, and keeps null input as null. Daft returns
        # null for every non-match if `other` contains a null, so drop those.
        values = [v for v in other if v is not None]
        if values:
            return self._with_elementwise(lambda _input: _input.is_in(values))
        # With an empty list, Daft returns `False` for null input, too.
        return self._with_elementwise(
            lambda _input: F.when(~_input.is_null(), _input.is_in(values))
        )

    def round(self, decimals: int) -> DaftExpr:
        return self._with_elementwise(lambda _input: _input.round(decimals))

    def floor(self) -> DaftExpr:
        return self._with_elementwise(lambda _input: _input.floor())

    def ceil(self) -> DaftExpr:
        return self._with_elementwise(lambda _input: _input.ceil())

    def fill_null(self, value: DaftExpr, strategy: Any, limit: int | None) -> DaftExpr:
        if strategy is not None:
            msg = "todo"
            raise NotImplementedError(msg)

        return self._with_elementwise(
            lambda _input, value: _input.fill_null(value), value=value
        )

    def log(self, base: float) -> DaftExpr:
        return self._with_elementwise(lambda expr: expr.log(base=base))

    def exp(self) -> DaftExpr:
        return self._with_elementwise(lambda expr: expr.exp())

    def sqrt(self) -> DaftExpr:
        return self._with_elementwise(lambda expr: expr.sqrt())

    def sin(self) -> DaftExpr:
        return self._with_elementwise(lambda expr: expr.sin())

    def cos(self) -> DaftExpr:
        return self._with_elementwise(lambda expr: expr.cos())

    def skew(self) -> DaftExpr:
        def func(df: DaftLazyFrame, expr: Expression) -> Expression:
            # An empty or all-null column has the `Null` dtype, which Daft rejects.
            if df._native_dtype(expr).is_null():
                return expr.cast(DataType.float64()).skew()
            return expr.skew()

        return self._with_callable_frame(func)

    def median(self) -> DaftExpr:
        def func(df: DaftLazyFrame, expr: Expression) -> Expression:
            if not df._native_dtype(expr).is_numeric():
                msg = "`median` operation not supported for non-numeric input type."
                raise InvalidOperationError(msg)
            return F.median(expr)

        return self._with_callable_frame(func)

    def quantile(
        self, quantile: float, interpolation: RollingInterpolationMethod
    ) -> DaftExpr:
        if interpolation != "linear":
            msg = "Only linear interpolation is supported for Daft quantile."
            raise NotImplementedError(msg)
        return self._with_callable(lambda expr: F.percentile(expr, quantile))

    def _first_last(
        self, func: Callable[[Expression], Expression], order_by: Sequence[str]
    ) -> DaftExpr:
        name = func.__name__.removesuffix("_value")

        def f(expr: Expression) -> Expression:
            msg = f"`{name}` is only supported for Daft within `over`."
            raise NotImplementedError(msg)

        def window_f(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            if order_by and inputs.order_by:  # pragma: no cover
                msg = f"Can't specify both `order_by` in `over` and `{name}`."
                raise InvalidOperationError(msg)
            if not order_by and not inputs.order_by:  # pragma: no cover
                msg = f"Must specify `order_by` either in `over` or `{name}`."
                raise InvalidOperationError(msg)
            # Daft's `first_value`/`last_value` require an explicit frame.
            return [
                self._window_expression(
                    func(expr),
                    inputs.partition_by,
                    inputs.order_by or order_by,
                    rows_start=Window.unbounded_preceding,
                    rows_end=Window.unbounded_following,
                )
                for expr in self(df)
            ]

        return self._with_callable(f, window_f)

    def first(self, order_by: Sequence[str] = ()) -> DaftExpr:
        return self._first_last(F.first_value, order_by)

    def last(self, order_by: Sequence[str] = ()) -> DaftExpr:
        return self._first_last(F.last_value, order_by)

    def any_value(self, *, ignore_nulls: bool) -> DaftExpr:
        return self._with_callable(
            lambda expr: F.any_value(expr, ignore_nulls=ignore_nulls)
        )

    @classmethod
    def _is_expr(cls, obj: DaftExpr) -> TypeIs[DaftExpr]:
        return hasattr(obj, "__narwhals_expr__")

    def _with_window_function(self, window_function: WindowFunction) -> DaftExpr:
        return self.__class__(
            self._call,
            window_function,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            version=self._version,
        )

    def cum_sum(self, *, reverse: bool) -> DaftExpr:
        return self._with_window_function(self._cum_window_func("sum", reverse=reverse))

    def cum_max(self, *, reverse: bool) -> DaftExpr:
        return self._with_window_function(self._cum_window_func("max", reverse=reverse))

    def cum_min(self, *, reverse: bool) -> DaftExpr:
        return self._with_window_function(self._cum_window_func("min", reverse=reverse))

    def cum_count(self, *, reverse: bool) -> DaftExpr:
        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            descending = list(extend_bool(reverse, len(inputs.order_by)))
            nulls_first = list(extend_bool(not reverse, len(inputs.order_by)))
            return [
                self._window_expression(
                    expr.count(),
                    inputs.partition_by,
                    inputs.order_by,
                    descending=descending,
                    nulls_first=nulls_first,
                    rows_end=0,
                )
                for expr in self(df)
            ]

        return self._with_window_function(func)

    def cum_prod(self, *, reverse: bool) -> DaftExpr:
        return self._with_window_function(
            self._cum_window_func("product", reverse=reverse)
        )

    def rolling_sum(
        self, window_size: int, *, min_samples: int, center: bool
    ) -> DaftExpr:
        return self._with_window_function(
            self._rolling_window_func("sum", window_size, min_samples, center=center)
        )

    def rolling_mean(
        self, window_size: int, *, min_samples: int, center: bool
    ) -> DaftExpr:
        return self._with_window_function(
            self._rolling_window_func("mean", window_size, min_samples, center=center)
        )

    def rolling_var(
        self, window_size: int, *, min_samples: int, center: bool, ddof: int
    ) -> DaftExpr:
        return self._with_window_function(
            self._rolling_window_func(
                "var", window_size, min_samples, ddof=ddof, center=center
            )
        )

    def rolling_std(
        self, window_size: int, *, min_samples: int, center: bool, ddof: int
    ) -> DaftExpr:
        return self._with_window_function(
            self._rolling_window_func(
                "std", window_size, min_samples, ddof=ddof, center=center
            )
        )

    def is_first_distinct(self) -> DaftExpr:
        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            descending = list(extend_bool(False, len(inputs.order_by)))
            return [
                self._window_expression(
                    F.row_number(),
                    (*inputs.partition_by, expr),
                    inputs.order_by,
                    descending=descending,
                )
                == lit(1)
                for expr in self(df)
            ]

        return self._with_window_function(func)

    def is_last_distinct(self) -> DaftExpr:
        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            descending = list(extend_bool(True, len(inputs.order_by)))
            nulls_first = list(extend_bool(False, len(inputs.order_by)))
            return [
                self._window_expression(
                    F.row_number(),
                    (*inputs.partition_by, expr),
                    inputs.order_by,
                    descending=descending,
                    nulls_first=nulls_first,
                )
                == lit(1)
                for expr in self(df)
            ]

        return self._with_window_function(func)

    def is_unique(self) -> DaftExpr:
        def _is_unique(expr: Expression, *partition_by: str | Expression) -> Expression:
            return self._window_expression(
                expr.count(mode="all"), (expr, *partition_by)
            ) == lit(1)

        def _unpartitioned_is_unique(expr: Expression) -> Expression:
            return _is_unique(expr)

        def _partitioned_is_unique(
            df: DaftLazyFrame, inputs: WindowInputs
        ) -> Sequence[Expression]:
            assert not inputs.order_by  # noqa: S101
            return [_is_unique(expr, *inputs.partition_by) for expr in self(df)]

        return self._with_callable(_unpartitioned_is_unique)._with_window_function(
            _partitioned_is_unique
        )

    def diff(self) -> DaftExpr:
        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            window = self._window_expression
            descending = list(extend_bool(False, len(inputs.order_by)))
            nulls_first = list(extend_bool(True, len(inputs.order_by)))
            return [
                op.sub(
                    expr,
                    window(
                        F.lag(expr),
                        inputs.partition_by,
                        inputs.order_by,
                        descending=descending,
                        nulls_first=nulls_first,
                    ),
                )
                for expr in self(df)
            ]

        return self._with_window_function(func)

    def shift(self, n: int) -> DaftExpr:
        def func(df: DaftLazyFrame, inputs: WindowInputs) -> Sequence[Expression]:
            window = self._window_expression
            descending = list(extend_bool(False, len(inputs.order_by)))
            nulls_first = list(extend_bool(True, len(inputs.order_by)))
            return [
                window(
                    F.lag(expr, n),
                    inputs.partition_by,
                    inputs.order_by,
                    descending=descending,
                    nulls_first=nulls_first,
                )
                for expr in self(df)
            ]

        return self._with_window_function(func)

    def rank(self, method: RankMethod, *, descending: bool) -> DaftExpr:
        if method in {"min", "max", "average"}:
            func = F.rank()
        elif method == "dense":
            func = F.dense_rank()
        else:  # method == "ordinal"
            func = F.row_number()

        def _rank(
            expr: Expression,
            partition_by: Sequence[str | Expression] = (),
            *,
            descending: bool,
        ) -> Expression:
            count_expr = expr.count(mode="all")
            window_kwargs: dict[str, Any] = {
                "partition_by": partition_by,
                "order_by": (expr,),
                "descending": [descending],
                "nulls_first": [False],
            }
            count_window_kwargs: dict[str, Any] = {
                "partition_by": (*partition_by, expr)
            }
            window = self._window_expression
            if method == "max":
                rank_expr = op.sub(
                    op.add(
                        window(func, **window_kwargs),
                        window(count_expr, **count_window_kwargs),
                    ),
                    # A plain `1` would promote the `UInt64` rank to `Float64`.
                    lit(1).cast(DataType.uint64()),
                )
            elif method == "average":
                rank_expr = op.add(
                    window(func, **window_kwargs),
                    op.truediv(
                        op.sub(window(count_expr, **count_window_kwargs), lit(1)),
                        lit(2.0),
                    ),
                )
            else:
                rank_expr = window(func, **window_kwargs)
            return F.when(~F.is_null(expr), rank_expr)

        def _unpartitioned_rank(expr: Expression) -> Expression:
            return _rank(expr, descending=descending)

        def _partitioned_rank(
            df: DaftLazyFrame, inputs: WindowInputs
        ) -> Sequence[Expression]:
            if inputs.order_by:
                msg = "`rank` followed by `over` with `order_by` specified is not supported for Daft."
                raise NotImplementedError(msg)
            return [
                _rank(expr, inputs.partition_by, descending=descending)
                for expr in self(df)
            ]

        return self._with_callable(_unpartitioned_rank, _partitioned_rank)

    def fill_nan(self, value: float | None) -> DaftExpr:
        def func(expr: Expression) -> Expression:
            if value is None:
                return F.when(expr.is_nan(), lit(None)).otherwise(expr)
            return expr.fill_nan(lit(value))

        return self._with_callable(func)

    @property
    def name(self) -> ExprNameNamespace:
        return ExprNameNamespace(self)

    @property
    def str(self) -> ExprStringNamespace:
        return ExprStringNamespace(self)

    @property
    def dt(self) -> ExprDateTimeNamesSpace:
        return ExprDateTimeNamesSpace(self)

    @property
    def list(self) -> ExprListNamespace:
        return ExprListNamespace(self)

    drop_nulls = not_implemented()
    filter = not_implemented()
    ewm_mean = not_implemented()
    kurtosis = not_implemented()
    map_batches = not_implemented()
    mode = not_implemented()
    replace_strict = not_implemented()
    unique = not_implemented()
    to_time = not_implemented()

    # namespaces
    cat = not_implemented()  # pyright: ignore[reportAssignmentType]
    struct = not_implemented()  # pyright: ignore[reportAssignmentType]


def _floordiv(
    df: DaftLazyFrame,
    dividend: Expression,
    divisor: Expression,
    *,
    divisor_value: float | None = None,
) -> Expression:
    dtype = df._native_dtype(dividend + divisor)
    if not dtype.is_integer():
        # `/` promotes e.g. Float32 to Float64.
        return (dividend / divisor).floor().cast(dtype)
    # Mixed integer types (e.g. UInt16 with an Int64 literal) don't combine in all ops.
    dividend, divisor = dividend.cast(dtype), divisor.cast(dtype)
    if str(dtype).startswith("UInt"):
        return dividend // _nonzero(divisor, divisor_value)
    if divisor_value == -1:
        return F.negate(dividend.cast(dtype))  # wraps for MIN, like Polars
    if not divisor_value:
        # Daft panics on MIN // -1, Polars wraps: divide by 1, negate afterwards.
        sign = lit(1).cast(dtype) - (divisor == lit(-1)).cast(dtype) * lit(2).cast(
            dtype
        )
        quotient = (dividend // _nonzero(divisor * sign, None)) * sign
    else:
        quotient = dividend // divisor
    # Daft's `//` truncates toward zero, Polars floors: step down where the
    # remainder is non-zero and its sign differs from the divisor's. Arithmetic
    # on the boolean is several times cheaper than `when` in Daft.
    remainder = dividend - quotient * divisor
    rounded_up = (remainder != lit(0)) & ((remainder ^ divisor) < lit(0))
    return quotient - rounded_up.cast(dtype)


def _mod(
    df: DaftLazyFrame,
    dividend: Expression,
    divisor: Expression,
    *,
    divisor_value: float | None = None,
) -> Expression:
    dtype = df._native_dtype(dividend + divisor)
    if not dtype.is_integer():
        # Polars' float modulo, including NaN for a zero or infinite divisor.
        return (dividend - divisor * (dividend / divisor).floor()).cast(dtype)
    # Mixed integer types (e.g. UInt16 with an Int64 literal) don't combine in all ops.
    dividend, divisor = dividend.cast(dtype), divisor.cast(dtype)
    if str(dtype).startswith("UInt"):
        return dividend % _nonzero(divisor, divisor_value)
    if divisor_value == -1:
        return dividend * lit(0).cast(dtype)  # `% -1` is 0, but panics for MIN in Daft
    if not divisor_value:
        # Daft panics on MIN % -1, Polars returns 0, as does `% 1`.
        one = (divisor == lit(-1)).cast(dtype)
        divisor = _nonzero(divisor + one * lit(2).cast(dtype), None)
    remainder = dividend % divisor
    # Daft's `%` takes the sign of the dividend, Polars that of the divisor.
    wrong_sign = (remainder != lit(0)) & ((remainder ^ divisor) < lit(0))
    return remainder + divisor * wrong_sign.cast(dtype)


def _nonzero(divisor: Expression, divisor_value: float | None) -> Expression:
    """Null out a zero integer divisor: Daft panics on it, Polars returns null."""
    return divisor if divisor_value else F.when(divisor != lit(0), divisor)


def _literal_value(expr: DaftExpr) -> float | None:
    value = evaluate_literal(expr) if expr._metadata.is_literal else None
    return cast("float | None", value)
