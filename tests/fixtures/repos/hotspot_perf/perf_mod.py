def count_matches(items: list[int], targets: list[int]) -> int:
    total = 0
    for target in targets:
        if target in items:
            total += 1
    return total
