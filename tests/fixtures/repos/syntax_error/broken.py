"""Fixture with a syntax error alongside a valid function."""


def broken(:
    return 1


def still_valid(x: int) -> int:
    return x + 1
