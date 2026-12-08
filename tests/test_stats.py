import pytest

from agentgate.stats import is_flaky, mean, pass_rate, percentile, wilson_interval


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        # Reference values computed independently by hand from the Wilson formula.
        (8, 10, 0.4902, 0.9433),
        (10, 10, 0.7225, 1.0),
        (0, 10, 0.0, 0.2775),
        (5, 10, 0.2366, 0.7634),
        (27, 30, 0.7438, 0.9654),
        (85, 100, 0.7672, 0.9069),
    ],
)
def test_wilson_matches_reference_values(successes, n, low, high) -> None:
    lo, hi = wilson_interval(successes, n)
    assert lo == pytest.approx(low, abs=1e-4)
    assert hi == pytest.approx(high, abs=1e-4)


def test_wilson_narrows_with_more_data() -> None:
    small = wilson_interval(9, 10)
    large = wilson_interval(900, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0]) / 5


def test_wilson_edge_cases() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_percentile_linear_interpolation() -> None:
    data = [4, 1, 3, 2]  # unsorted on purpose
    assert percentile(data, 50) == 2.5
    assert percentile(data, 95) == pytest.approx(3.85)
    assert percentile(data, 0) == 1
    assert percentile(data, 100) == 4
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None
    with pytest.raises(ValueError):
        percentile(data, 101)


def test_mean_pass_rate_flaky() -> None:
    assert mean([1, 2, 3]) == 2
    assert mean([]) is None
    assert pass_rate(2, 3) == pytest.approx(0.6667, abs=1e-4)
    assert pass_rate(0, 0) is None
    assert is_flaky(2 / 3)
    assert not is_flaky(1.0)
    assert not is_flaky(0.0)
    assert not is_flaky(None)
