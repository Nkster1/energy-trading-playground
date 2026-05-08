from datetime import datetime, timedelta


def future_timestamps(last_known: datetime, horizon: int, freq: str) -> list[datetime]:
    """Return `horizon` timestamps spaced by `freq` starting one step after `last_known`."""
    freq_to_delta: dict[str, timedelta] = {
        "1h": timedelta(hours=1),
        "h": timedelta(hours=1),
        "hours": timedelta(hours=1),
        "1d": timedelta(days=1),
        "d": timedelta(days=1),
        "days": timedelta(days=1),
    }
    delta = freq_to_delta.get(freq)
    if delta is None:
        raise ValueError(f"Unsupported freq '{freq}'. Supported: {list(freq_to_delta)}")
    return [last_known + delta * i for i in range(1, horizon + 1)]
