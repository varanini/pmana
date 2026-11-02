import pathlib
import datetime
import inspect
import h5py
import numpy as np
import pandas as pd

def IterateCERN_CSV(
    CampaignPath,
    Analyze,
    START_FROM=None,
    END_AT=None,
    EXCLUDE_DATE=None,
    EXCLUDE_WINDOW=None,
    COLDBOX=True
):

    CampaignPath = pathlib.Path(CampaignPath)
    print(CampaignPath)
    print(list(CampaignPath.glob("Record_*.csv"))[:5])
    Output = []
    Failed = []

    MONTH_ABBR = {
        'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,
        'May': 5, 'Jun': 6, 'Jul': 7, 'Aug': 8,
        'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
    }

    for FilePath in sorted(CampaignPath.glob("Record_*.csv")):

        _, year, month, day, hour, minute = FilePath.stem.split("_")

        t = datetime.datetime(
            year=int(year),
            month=int(MONTH_ABBR[month]),
            day=int(day),
            hour=int(hour),
            minute=int(minute)
        )

        if START_FROM is not None and t <= START_FROM:
            continue

        if END_AT is not None and t >= END_AT:
            continue

        if EXCLUDE_DATE is not None and t in EXCLUDE_DATE:
            continue

        if EXCLUDE_WINDOW is not None and any(
            w[0] <= t <= w[1] for w in EXCLUDE_WINDOW
        ):
            continue

        try:

            if COLDBOX and "Timestamp" in inspect.signature(Analyze).parameters:
                CHOutput = Analyze(FilePath, Timestamp=t)
            else:
                CHOutput = Analyze(FilePath)

            CHOutput.extend([t])
            Output.append(CHOutput)

        except Exception as e:

            print(f"  -> FAILED: {FilePath} ({repr(e)})")
            Failed.append((FilePath, repr(e)))

    print(f"\n[IterateCERN_CSV] Total measurements: {len(Output)}")
    print(f"[IterateCERN_CSV] Total failures: {len(Failed)}")

    return Output

def IterateCERN(
    CampaignPath,
    Analyze,
    YEAR=2025,
    MONTH=12,
    START_FROM=None,
    END_AT=None,
    EXCLUDE_DATE=None,
    EXCLUDE_WINDOW=None,
):
    import os
    import inspect
    CampaignPath = pathlib.Path(CampaignPath)

    Output = []

    print(f"[IterateCERN] Campaign path: {CampaignPath}")

    for p in CampaignPath.iterdir():
        print(p, "DIR" if p.is_dir() else "FILE")

    
    accepts_timestamp = "Timestamp" in inspect.signature(Analyze).parameters
    # days
    for DayPath in sorted(CampaignPath.glob('*')):

        DayName = os.path.basename(DayPath)

        if not DayName.isnumeric():
            continue

        print(f"\n[DAY] {DayPath}")

        Day = int(DayName)

            # hours
        for HourPath in sorted(DayPath.glob('*')):

            print(f"  [HOUR] {HourPath}")

            HourName = os.path.basename(HourPath)

            if not HourName.isnumeric():
                print("    -> skipped")
                continue

            Hour = int(HourName)

            # minutes
            for MinutePath in sorted(HourPath.glob('*')):

                print(f"    [MINUTE] {MinutePath}")

                MinuteName = os.path.basename(MinutePath)

                if not MinuteName.isnumeric():
                    print("      -> skipped")
                    continue

                Minute = int(MinuteName)

                try:

                    #print(
                    #    f"      -> analyzing "
                    #    f"{Day:02d} "
                    #    f"{Hour:02d}:{Minute:02d}"
                    #)

                    t = datetime.datetime(
                        year=YEAR,
                        month=MONTH,
                        day=Day,
                        hour=Hour,
                        minute=Minute
                    )
                    if START_FROM is not None and t <= START_FROM:
                        continue

                    if END_AT is not None and t >= END_AT:
                        continue

                    if EXCLUDE_DATE is not None and t in EXCLUDE_DATE:
                        continue

                    if EXCLUDE_WINDOW is not None and any(
                        w[0] <= t <= w[1] for w in EXCLUDE_WINDOW
                    ):
                        continue

                    if accepts_timestamp:
                        CHOutput = Analyze(MinutePath, Timestamp=t)
                    else:
                        CHOutput = Analyze(MinutePath)

                    CHOutput.extend([t])

                    Output.append(CHOutput)

                    print("      -> success",CHOutput)

                except Exception as e:

                    print(
                        f"      -> FAILED: {repr(e)}"
                    )

    print(f"\n[IterateCERN] Total measurements: {len(Output)}")

    return Output
import datetime
import pathlib
import h5py
import numpy
import pandas

N_CHANNELS = 6   # F1-F4 = purity monitor channels, F5/F6 = auxiliary (test pulse, ...)

def ReadH5Channel(group, row):
    """One channel's histogram for one row, or None if unavailable."""
    if not group['available'][row]:
        return None
    n = int(group['n_bins'][row])
    offset = group['offset'][row]
    width = group['bin_width'][row]
    counts = group['counts'][row, :n]
    return pandas.DataFrame({
        'BinCenter': offset + width * numpy.arange(n),
        'Population': counts.astype(float),
    })

def IterateH5Campaign(campaign_path, Analyze, START_FROM=None, END_AT=None):
    """
    Iterate over every row of every .h5 file in a directory and call
    Analyze(Data, Timestamp=t). Data[i] is channel F{i+1} as a DataFrame
    with BinCenter/Population, or None if unavailable in that row.
    Indices 0-3 are F1-F4; indices 4 and 5 are F5 and F6.
    """
    campaign_path = pathlib.Path(campaign_path)
    Output = []
    for file_path in sorted(campaign_path.glob("*.h5")):
        with h5py.File(file_path, 'r') as f:
            n_rows = f['timestamp'].shape[0]
            for row in range(n_rows):
                t = datetime.datetime.fromisoformat(f['timestamp'][row].decode('utf-8'))
                if START_FROM is not None and t <= START_FROM:
                    continue
                if END_AT is not None and t >= END_AT:
                    continue
                try:
                    Data = [
                        ReadH5Channel(f[f'F{i+1}'], row) if f'F{i+1}' in f else None
                        for i in range(N_CHANNELS)
                    ]
                    result = Analyze(str(file_path), Data=Data, Timestamp=t)
                    if result is not None:
                        Output.append(result)
                except Exception as e:
                    print(f"  -> FAILED: {file_path} row {row} ({e!r})")
    print(f"\n[IterateH5Campaign] Total measurements: {len(Output)}")
    return Output