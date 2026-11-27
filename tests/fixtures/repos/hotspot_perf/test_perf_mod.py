from perf_mod import count_matches


def test_count_matches() -> None:
    assert count_matches([1, 2, 3, 4], [2, 4, 9]) == 2
