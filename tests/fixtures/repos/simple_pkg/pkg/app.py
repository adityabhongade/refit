"""Application entry point."""

from .math_ops import Calculator, add


def run_calc(x: int, y: int) -> int:
    calc = Calculator()
    return add(x, y) + calc.multiply(x, y)
