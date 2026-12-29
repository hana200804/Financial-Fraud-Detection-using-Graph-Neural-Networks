import pandas as pd


def assign_split(time_step: pd.Series, ranges: dict) -> pd.Series:
    assigned = pd.Series(index=time_step.index, dtype="object", name="split")
    previous_end = None
    for name, (start, end) in sorted(ranges.items(), key=lambda item: item[1][0]):
        if start > end:
            raise ValueError(f"Split {name} starts at {start} after its end at {end}")
        if previous_end is not None and start <= previous_end:
            raise ValueError(f"Split {name} overlaps the previous range")
        assigned.loc[time_step.between(start, end)] = name
        previous_end = end

    unassigned = time_step[assigned.isna()]
    if not unassigned.empty:
        raise ValueError(
            f"Time steps outside the configured split ranges: {unassigned.unique().tolist()}"
        )
    return assigned
