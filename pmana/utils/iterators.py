import pathlib
import datetime
import inspect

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

    MONTH_ABBR = {
        'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,
        'May': 5, 'Jun': 6, 'Jul': 7, 'Aug': 8,
        'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
    }

    # ----------------------------------------
    # LOOP INSIDE FUNCTION
    # ----------------------------------------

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



        if COLDBOX and "Timestamp" in inspect.signature(Analyze).parameters:
            print('timestamping',COLDBOX)
            CHOutput = Analyze(FilePath, Timestamp=t)
        else:
            CHOutput = Analyze(FilePath)



        CHOutput.extend([t])

        Output.append(CHOutput)

    # ----------------------------------------
    # RETURN OUTSIDE LOOP
    # ----------------------------------------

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
    CampaignPath = pathlib.Path(CampaignPath)

    Output = []

    print(f"[IterateCERN] Campaign path: {CampaignPath}")

    for p in CampaignPath.iterdir():
        print(p, "DIR" if p.is_dir() else "FILE")

    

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

                    CHOutput = Analyze(MinutePath)

                    CHOutput.extend([t])

                    Output.append(CHOutput)

                    print("      -> success")

                except Exception as e:

                    print(
                        f"      -> FAILED: {repr(e)}"
                    )

    print(f"\n[IterateCERN] Total measurements: {len(Output)}")

    return Output