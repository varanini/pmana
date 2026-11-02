import os
import glob
import numpy
import pandas
import scipy
import pathlib
import datetime

from pmana.utils.io import ExtractSingleMeasurement, ExtractFileTimes
from pmana.utils.fitting import Gaus

def Iterate(
    CampaignPath,
    Analyze,
    TimeMapping,
    DIR_KEY = '0*'
):
    """
        Input
        ---
        CampaignPath :  str
                        Filesystem path containing measurements.
        
        Analyze : function
                  Analyzer function acting on a measurement.

        TimeMapping : dataframe
                      Mapping between times and filenames.

        Output
        ---
        Provides an array with the results.
    """

    CampaignPath = pathlib.Path(CampaignPath)

    Output = []

    # loop over measurements in the campaign
    for MeasurementPath in CampaignPath.glob(DIR_KEY):

        # analyze the measurement
        CHOutput = Analyze(MeasurementPath)

        # get the measurement time
        if TimeMapping is not None: 
            MeasurementPaths = glob.glob(str(MeasurementPath) + "/*")
            if not MeasurementPaths:
                print(f"No time mapping for {MeasurementPath}")
                continue
            t = TimeMapping[TimeMapping['FileName'] == os.path.basename(MeasurementPaths[0])].iloc[0]['Date']
        else:
            t = datetime.datetime.strptime(
                os.path.basename(MeasurementPath), 
                "%Y%m%d_%H%M%S"
            )

        # get measurement number
        n = int(os.path.basename(MeasurementPath))

        CHOutput.extend([t, n])
        Output.append(CHOutput)

    return Output

def IterateCERN(
    CampaignPath,
    Analyze,
    YEAR = 2025,
    MONTH = 12
):
    """
        In the CERN data structure, directory tells the time.
        Measurements are orgainzed in days, hour, minutes.

        Input
        ---
        CampaignPath :  str
                        Filesystem path containing measurements.
        
        Analyze : function
                  Analyzer function acting on a measurement.

        Output
        ---
        Provides an array with the results.
    """

    CampaignPath = pathlib.Path(CampaignPath)

    Output = []

    # days
    for DayPath in CampaignPath.glob('*'):
        if not os.path.basename(DayPath).isnumeric():
            continue 
        Day = int(os.path.basename(DayPath))

        # hours
        for HourPath in DayPath.glob("*"):
            Hour = int(os.path.basename(HourPath))

            # minutes
            for MinutePath in HourPath.glob("*"):
                Minute = int(os.path.basename(MinutePath))

                # analyze the measurement
                CHOutput = Analyze(MinutePath)

                ### extract date
                t = datetime.datetime(
                    year = YEAR, 
                    month = MONTH, 
                    day = Day, 
                    hour = Hour, 
                    minute = Minute)

                CHOutput.extend([t])
                Output.append(CHOutput)
                
    return Output

def GaussianFitToChannel(
    MeasurementPath,
    Data=None,                  # <-- new: allow passing pre-loaded data
    Timestamp=None, 
    rebin = False,
    debug = False,
    IS_DT5781 = False,
    IS_CSV = False,
    DELIMITER = ';',
    MASK_TESTPULSE = False,
    TESTPULSE_LOW_LIM = None,
    TESTPULSE_HIGH_LIM = None,
    SKIP_NROWS = 0,
    BINNAME = 'BinCenter',
    COUNTNAME = 'Population'
):
    """
        Analyze a single measurement, extracting for each channel
        the mean and the standard deviation from a Gaussian fit,
        along with their fit errors.

        Input
        ---
        MeasurementPath : str
                          Filesystem path containing measurements.
        
        rebin : bool, optional

        debug : bool, optional

        BINNAME : string, optional

        COUNTNAME : string, optional

        Output
        ---
        Provides a Pandas dataframe with the results.
    """
    
    Output = []
    
    if Data is None:

        print(f"analyzing File: {MeasurementPath}")
        # extract measurement data
        if IS_DT5781:
            Data = ExtractSingleMeasurement(MeasurementPath,
                CHANNEL_KEY = 'CH*', N_SKIP_LINES = 3, COL_NAMES = ['c0', 'c1', 'c2'], DELIMITER = ' ')
        if not IS_DT5781 and IS_CSV:
            Data = ExtractSingleMeasurement(
                MeasurementPath,
                IS_CSV = True,
                COL_NAMES = ['binCenter', 'F1', 'F2', 'F3', 'F4'],
                DELIMITER = ','
            )
        else:
            Data = ExtractSingleMeasurement(MeasurementPath,
                DELIMITER = DELIMITER)

    else:

        if debug:
            print(f"[Analyze] Using pre-loaded Data ({Timestamp})")
        # avoid modifying caller's spectra
        Data = [d.copy() for d in Data]

    if debug:
        print(f"[Analyze] Extracted {len(Data)} channels")


    for i, CHData in enumerate(Data):
        print(f"\n========== CHANNEL {i} ==========",TESTPULSE_LOW_LIM[i])

        if SKIP_NROWS > 0:
            CHData = CHData.iloc[SKIP_NROWS:].reset_index(drop=True)

        # dedicated test-pulse analysis        
        if MASK_TESTPULSE:
            CHData = CHData[CHData[BINNAME] > TESTPULSE_LOW_LIM[i]].reset_index(drop=True)

        print('after masking tp')
        # avoid empty channels
        if len(CHData) < 10:
            continue
        
        # adaptively extract bin edges
        Diffs = numpy.diff(sorted(CHData[BINNAME]))
        BinWidth = round(numpy.median(Diffs), 6)
        BinEdges = numpy.append(CHData[BINNAME] - BinWidth / 2, CHData[BINNAME].iloc[-1] + BinWidth / 2)
        if rebin:
            BinEdges = BinEdges[::2]

        # binned channel data
        y, bins = numpy.histogram(
            CHData[BINNAME],
            bins = BinEdges,
            weights = CHData[COUNTNAME]
        )
        x = (bins[:-1] + bins[1:]) / 2
        FIT_MIN = TESTPULSE_LOW_LIM[i]
        FIT_MAX = TESTPULSE_LOW_LIM[i]+0.4

        FIT_MIN = TESTPULSE_LOW_LIM[i]
        FIT_MAX = TESTPULSE_LOW_LIM[i] + 0.4

        FIT_MAX = (
            TESTPULSE_HIGH_LIM[i]
            if TESTPULSE_HIGH_LIM is not None
            else TESTPULSE_LOW_LIM[i] + 0.4
        )
        mask = (x >= FIT_MIN) & (x <= FIT_MAX)

        xfit = x[mask]
        yfit = y[mask]

        # -----------------------------------------
        # initial guesses
        # -----------------------------------------

        xfit = x[mask]
        yfit = y[mask]
        idxMax = numpy.argmax(yfit)
        posMax = xfit[idxMax]

        # weighted_mean = numpy.average(x, weights=yfit)

        # weighted_std = numpy.sqrt(
        #     numpy.average((x - weighted_mean)**2, weights=yfit)
        # )

        # # protect against sigma = 0
        # if weighted_std <= 0:
        #     weighted_std = (xfit.max() - xfit.min()) / 5

        # -----------------------------------------
        # define fit region
        # -----------------------------------------
        print('defining region',posMax)
        FIT_HALF_WIDTH_LOW  = 0.1
        FIT_HALF_WIDTH_HIGH = 0.1

        mask = (
            (xfit > posMax - FIT_HALF_WIDTH_LOW) &
            (xfit < posMax + FIT_HALF_WIDTH_HIGH)
        )

        xfit = xfit[mask]
        yfit = yfit[mask]

        # remove empty bins
        valid = yfit > 0

        xfit = xfit[valid]
        yfit = yfit[valid]

        # require enough points
        if len(xfit) < 5:

            if debug:
                print(f"[Analyze] Too few fit points")
                print(f"[Analyze] Channel {i}")
                print(f"[Analyze] Window {FIT_RANGE}")
                print(f"[Analyze] xfit = {xfit}")

            Output.extend([numpy.nan]*4)
            continue



        # -----------------------------------------
        # fit
        # -----------------------------------------
        # ---------------------------------------

        A0 = yfit.max()
        mu0 = posMax

        # fixed reasonable value
        sigma0 = 0.02

        p0 = [A0, mu0, sigma0]
        try:
                        # initial guesses
            A0     = yfit.max()
            mu0    = posMax
            sigma0 = 0.02

            B0     = yfit.min()
            lamb0  = 10

            p0 = [A0, mu0, sigma0, B0, lamb0]
            bounds = (
                [0, xfit.min(), 0, 0, 0],   # lower
                [numpy.inf, xfit.max(), 1, numpy.inf, numpy.inf]  # upper
            )

            pars, covs = scipy.optimize.curve_fit(
                GausPlusExp,
                xfit,
                yfit,
                p0=p0,
                bounds=bounds,
                maxfev=10000
            )

            errs = numpy.sqrt(numpy.diag(covs))

        except Exception as e:
            debug = True
            if debug:
                print('posmax',posMax)
                print("\n[Analyze] =========================")
                print("[Analyze] Fit failed")
                print(f"[Analyze] File: {MeasurementPath}")
                print(f"[Analyze] Channel: {i}")
                print(f"[Analyze] Error: {repr(e)}")


                print(f"[Analyze] xfit range = [{xfit.min()}, {xfit.max()}]")
                print(f"[Analyze] yfit max   = {yfit.max()}")
                print(f"[Analyze] n points   = {len(xfit)}")

                print(f"[Analyze] Initial guesses:")
                print(f"    A     = {numpy.max(yfit)}")

                print(f"[Analyze] Any NaNs?")
                print(f"    xfit  = {numpy.isnan(xfit).any()}")
                print(f"    yfit  = {numpy.isnan(yfit).any()}")

                print(f"[Analyze] Any infs?")
                print(f"    xfit  = {numpy.isinf(xfit).any()}")
                print(f"    yfit  = {numpy.isinf(yfit).any()}")

                print("[Analyze] xfit values:")
                print(xfit)

                print("[Analyze] yfit values:")
                print(yfit)

                pars = [numpy.nan]*3
                errs = [numpy.nan]*3

        print(f"[Analyze] Peak position: {posMax}")
        print(f"[Analyze] Fit parameters: {pars}")
        #import matplotlib as plt
        import matplotlib.pyplot as plt
        #debug=True
        if debug:

            xfine = numpy.linspace(xfit.min(), xfit.max(), 500)

            yfine      = GausPlusExp(xfine, *pars)
            gaus_part  = Gaus(xfine, pars[0], pars[1], pars[2])
            expo_part  = pars[3] * numpy.exp(-pars[4] * xfine)

            fig, ax = plt.subplots(figsize=(6,4))
            ax.set_xlim(1.1,1.4)
            ax.step(x, y, where='mid', alpha=0.6, label='Data')

            ax.plot(xfine, yfine, lw=2, label='Total fit')
            ax.plot(xfine, gaus_part, ls='--', label='Gaussian')
            ax.plot(xfine, expo_part, ls=':', label='Exponential')

            ax.axvline(pars[1], color='k', ls='--', lw=1, alpha=0.7)

            title = f"Channel {i}: peak = {pars[1]:.5f} V"
            if Timestamp is not None:
                title += f" — {Timestamp:%Y-%m-%d %H:%M:%S}"

            ax.set_title(title)
            ax.set_ylim(0,400)
            ax.legend()
            plt.show()
        Output.append(pars[1]) ###< peak
        Output.append(errs[1]) ###< peak error
        Output.append(pars[2]) ###< width
        Output.append(errs[2]) ###< peak error

    return Output

def DumpCampaigns(
        DataPath
):
    """
        Input
        ---
        DataPath : str
                   Filesystem path containing measurements and mappings.

        Output
        ---
        Provides an array table with paths from all campaigns.
        Ordering: data, times, temperatures.
    """

    CampaignFiles = []

    # go over measurements
    for MeasurementPath in DataPath.glob("[!.]*"):

        # for each measurement, get the files
        for MeasurementElement in MeasurementPath.glob("[!.]*"):

            if "Time" in MeasurementElement.name:
                TimeMapping        = MeasurementElement
            elif "Temperature" in MeasurementElement.name:
                TemperatureMapping = MeasurementElement
            else:
                Data               = MeasurementElement

        CampaignFiles.append([Data, TimeMapping, TemperatureMapping])

    return CampaignFiles

def MergeCampaigns(
    DataPath,
    AnalyzeTimes,
    AnalyzeTemperatures,
    AnalyzeCampaign,
    AnalyzeMeas
):
    """
        Input
        ---
        DataPath : str
                   Filesystem path containing measurements and mappings.

        AnalyzeTimes : func
                       Module to extract the time mapping.

        AnalyzeTemperatures: func
                             Module to extract the temperatures.

        AnalyzeCampaign : func
                          Module that runs the analysis over a campaign.

        Output
        ---
        Provides an array with all measurements and a pandas DataFrame temperatures.
    """

    MergedOutput       = []
    MergedTemperatures = []

    # get files for each campaign
    # ordering: data, times, temperatures
    DataPath      = pathlib.Path(DataPath)
    CampaignFiles = DumpCampaigns(DataPath)

    for Files in zip(CampaignFiles):

        PATH_CAMPAIGN     = Files[0][0]
        PATH_TIMES        = Files[0][1]
        PATH_TEMPERATURES = Files[0][2]

        # get time mapping
        TimeMapping  = AnalyzeTimes(PATH_TIMES)

        # get temperature mapping
        Temperatures = AnalyzeTemperatures(PATH_TEMPERATURES)

        # analyze campaign
        Output       = AnalyzeCampaign(
            PATH_CAMPAIGN,   ###< path to restructured data
            AnalyzeMeas,     ###< analyzing module 
            TimeMapping      ###< file-to-time mapping
        )

        MergedOutput.extend(Output)
        MergedTemperatures.append(Temperatures)

    MergedTemperatures = pandas.concat(
        MergedTemperatures,
        ignore_index = True
    )

    return MergedOutput, MergedTemperatures
def rebin_by_factor(df, factor, xcol='BinCenter'):
    print(df.columns.tolist())

    df = df.copy().reset_index(drop=True)

    # group index
    groups = numpy.arange(len(df)) // factor

    rebinned = df.groupby(groups).agg({
        xcol: 'mean',   # new bin center
        **{col: 'sum' for col in df.columns if col != xcol}
    })

    return rebinned

def GausPlusExp(x, A, mu, sigma, B, lamb):
    gaus = A * numpy.exp(-(x - mu)**2 / (2 * sigma**2))
    expo = B * numpy.exp(-lamb * x)
    return gaus + expo
