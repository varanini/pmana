import numpy
import scipy
import pmana
import matplotlib.pyplot as plt

from pmana.purity.config import DEFAULT_ANALYSIS_CONFIGURATION, ResolveConfiguration

from pmana.utils.fitting import Gaus, TripleGaus
from pmana.utils.io import ExtractSingleMeasurement

def ExtractICPeak(
    MeasurementPath,
    BACKGROUND=None,
    BKG_MODE=None,   # None | "subtract" | "add"
    Timestamp = None,
    PM_TAG = 'Long',
    DEBUG_MODE = False,
    ANALYSIS_CONFIGURATION = DEFAULT_ANALYSIS_CONFIGURATION,
    REBIN = 1,
    PLOT = False
):

    """
        Input
        ---
        MeasurementPath : str
                          Path to data.
        
        Timestamp : datetime
                    Date corresponding to the measurement.
                    If `None`, it is ignored.
                    In practice, it is needed to have a time-dependent calibration.

        PM_TAG : str, `'Long'` or `'Short'`
                 What Pr.M. to process, with varying analysis configurations.

        DEBUG_MODE :   bool
                       Whether to save also the IC spectra to dataframe, along
                       with the full parameter list of the fitting function.

        ANALYSIS_CONFIGURATION : dict
                                 Some configuration parameters for analysis.
                                 Look in `pmana.purity.config` for defaults.
        Output
        ---
        Provides the IC peak position, IC peak width, and inner-outer scaling factor.
        Optionally provides the IC spectra.
    """
    
    if Timestamp is not None:
        ANALYSIS_CONFIGURATION = ResolveConfiguration(ANALYSIS_CONFIGURATION, Timestamp)

    # verify Pr.M. tag
    assert PM_TAG == 'Long' or PM_TAG == 'Short', \
           "The `PM_TAG` you used is not supported. Use `'Long'` or `'Short'`."

    # get data
    Data = ExtractSingleMeasurement(
        MeasurementPath,
        IS_CSV = True,
        COL_NAMES = ['binCenter', 'F1', 'F2', 'F3', 'F4'],
        DELIMITER = ','
    )
    #rebin data
    
    Data = [pmana.utils.anatestdata.rebin_by_factor(d, factor=REBIN) for d in Data]
    if BACKGROUND is not None and BKG_MODE is not None:
        RebinBkg = [pmana.utils.anatestdata.rebin_by_factor(d, factor=REBIN) for d in BACKGROUND]

        def op(d, b):
            if BKG_MODE == "subtract":
                return d - b
            elif BKG_MODE == "add":
                return d + b
            else:
                raise ValueError("BKG_MODE must be None, 'subtract', or 'add'")

        diff_list = [None] * len(Data)

        if PM_TAG == "Long":
            for i, (df, bkg) in enumerate(zip(Data, RebinBkg)):
                tmp = df.copy()
                tmp["Population"] = op(df["Population"], bkg["Population"])
                diff_list[i] = tmp

        elif PM_TAG == "Short":
            mapping = {0: 2, 1: 3}
            for i, df in enumerate(Data):
                tmp = df.copy()
                if i in mapping:
                    bkg = RebinBkg[mapping[i]]
                    tmp["Population"] = op(df["Population"], bkg["Population"])
                diff_list[i] = tmp

    else:
        diff_list = Data

    Data = diff_list
    
    print(f'Analyzing {MeasurementPath}...')
    print(f'[{PM_TAG}] Analyzing {MeasurementPath}...')
    print(f'[{PM_TAG}] Calibration is {ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration']} on inner and {ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration']} on outer.')

    # get inner anode
    CH_INNER = ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Channel']
    xInner = Data[CH_INNER]['BinCenter'] / ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration']
    yInner = Data[CH_INNER]['Population']

    # get outer anode
    CH_OUTER = ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Channel']
    xOuter = Data[CH_OUTER]['BinCenter'] / ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration']
    yOuter = Data[CH_OUTER]['Population']

    # identify the Compton edge on the outer channel
    COMPTON_SEARCH_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}ComptonSearchLimits']
    mask = (xOuter > COMPTON_SEARCH_LIMITS[0]) & (xOuter < COMPTON_SEARCH_LIMITS[1])
    indices = numpy.where(mask)[0]
    ComptonEdgeIdx = indices[numpy.argmax(yOuter[mask])]
    ComptonEdge = xOuter.iloc[ComptonEdgeIdx]

    # identify the valley before the Compton edge
    MIN_COMPTON_SEARCH_LOW_LIM = ANALYSIS_CONFIGURATION[f'{PM_TAG}MinComptonSearchLowLimit']
    mask = (xOuter > MIN_COMPTON_SEARCH_LOW_LIM) & (xOuter < ComptonEdge)
    indices = numpy.where(mask)[0]
    MinimumComptonIdx = indices[numpy.argmin(yOuter[mask])]
    MinimumComptonEdge = xOuter[MinimumComptonIdx]

    # identify the rising edge of the Compton edge
    MiddleComptonEdgeIdx = int((MinimumComptonIdx + ComptonEdgeIdx) / 2)
    MiddleComptonEdge = xOuter[MiddleComptonEdgeIdx]

    # normalize the outer spectrum on the inner spectrum, based on the chosen mode...
    MODE = ANALYSIS_CONFIGURATION[f'ComptonMode']
    match MODE:
        case 'rising':
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > MiddleComptonEdge - 0.025) & (xOuter < MiddleComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > MiddleComptonEdge - 0.025) & (xInner < MiddleComptonEdge + 0.025)])
            CE = MiddleComptonEdge
        case 'min':
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > MinimumComptonEdge - 0.025) & (xOuter < MinimumComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > MinimumComptonEdge - 0.025) & (xInner < MinimumComptonEdge + 0.025)])
            CE = MinimumComptonEdge
        case 'max':
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > ComptonEdge - 0.025) & (xOuter < ComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > ComptonEdge - 0.025) & (xInner < ComptonEdge + 0.025)])
            CE = ComptonEdge
        case _:
            print("Unavailable option, falling back to `rising`.")
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > MiddleComptonEdge - 0.025) & (xOuter < MiddleComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > MiddleComptonEdge - 0.025) & (xInner < MiddleComptonEdge + 0.025)])
            CE = MiddleComptonEdge
    ScalingFactor = yComptonEdge_Inner / yComptonEdge_Outer 

    # if there's an external scale factor, use that instead...
    if ANALYSIS_CONFIGURATION[f'ExternalScaleFactor{PM_TAG}Mode']:
        ScalingFactor = ANALYSIS_CONFIGURATION[f'ExternalScaleFactor{PM_TAG}']

    # logging...
    print(f"[{PM_TAG}] Inner/outer scale factor is {ScalingFactor}." )

    # equalize x axis
    xLow = numpy.max([numpy.min(xInner), numpy.min(xOuter)])
    xHigh = numpy.min([numpy.max(xInner), numpy.max(xOuter)])

    # get difference between inner spectrum and normalized outer spectrum
    InterpOuter = scipy.interpolate.interp1d(xOuter, yOuter, bounds_error=False, fill_value=0)
    yOuter_interp = InterpOuter(xInner)
    mask = (xInner > xLow) & (xInner < xHigh)
    xIC = xInner[mask]
    IC = yInner[mask] - yOuter_interp[mask] * ScalingFactor
    IC[IC < 0] = 0.


    # normalize outer spectrum
    yOuter_norm = yOuter_interp * ScalingFactor

    # difference spectrum
    diff = yInner[mask] - yOuter_norm[mask]

    # optional normalization for display
    norm = numpy.max(yInner[mask])
    
    if PLOT:
        fig, ax = plt.subplots(figsize=(7,4))

    # --- spectra ---
        ax.step(
            diff_list[CH_INNER]['BinCenter'],
            yInner,
            label='Inner',
            lw=2
        )

        ax.step(
            diff_list[CH_OUTER]['BinCenter'],
            yOuter * ScalingFactor,
            label='Outer (scaled)',
            lw=2
        )

    # --- IC difference ---
        ax.step(
            xIC,
            IC,
            label='IC (Inner - Outer)',
            lw=2,
            color='black'
        )


# --- cosmetics ---
        ax.set_xlabel("Pulse height [V]")
        ax.set_ylabel("Amplitude")
        ax.set_title(f"{PM_TAG} spectrum")

    # --- plot ---

    #ax.legend()
    if PLOT:
        ax.grid(alpha=0.4)
        if PM_TAG == "Long":
            ax.set_xlim(0.1,0.7)
        elif PM_TAG == "Short":
            ax.set_xlim(0.1,0.7)
    # extract IC peak
    IC_PEAK_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}ICPeakSearchLimits']
    IC_Pos_Idx = numpy.where((xIC >= IC_PEAK_LIMITS[0]) & (xIC <= IC_PEAK_LIMITS[1]))[0][numpy.argmax(IC[(xIC >= IC_PEAK_LIMITS[0]) & (xIC <= IC_PEAK_LIMITS[1])])]
    IC_Pos = xIC.iloc[IC_Pos_Idx] 

    # fit the IC peak around the identified max
    ICFitFunction = ANALYSIS_CONFIGURATION[f'ICFitter']
    GAUS_FIT_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}GausFitLimits']
    x_fit_data=xIC[(xIC > IC_Pos - GAUS_FIT_LIMITS[0]) & (xIC < IC_Pos + GAUS_FIT_LIMITS[1])]
    y_fit_data=IC[(xIC > IC_Pos - GAUS_FIT_LIMITS[0]) & (xIC < IC_Pos + GAUS_FIT_LIMITS[1])]
    try:
        pars, covs = scipy.optimize.curve_fit(
            ICFitFunction, 
            x_fit_data,
            y_fit_data,
            p0 = (IC[IC_Pos_Idx], xIC[IC_Pos_Idx], 0.1),
            maxfev = 2000
        ) 
        errs = numpy.sqrt(numpy.diag(covs))
    except RuntimeError:
        print(f"Catched a fit failure in {MeasurementPath}. Please look into it.")
        pars = numpy.ones(3)
        errs = numpy.ones(3)
        covs = numpy.ones(3)
    m1, m2, m3 = pars

    # centers
    c1 = m2
    c2 = m2 * 1.0747
    c3 = m2 * 1.0861
        # components
    g1 = m1 * numpy.exp(-(x_fit_data - c1)**2 / (m3**2))
    g2 = m1 * 0.262 * numpy.exp(-(x_fit_data - c2)**2 / (m3**2))
    g3 = m1 * 0.077 * numpy.exp(-(x_fit_data - c3)**2 / (m3**2))
    if PLOT:
        ax.plot(x_fit_data, g1, '--', color='blue',   label='Main Gaussian')
        ax.plot(x_fit_data, g2, '--', color='green',  label='2nd Gaussian')
        ax.plot(x_fit_data, g3, '--', color='purple', label='3rd Gaussian')
    errs = numpy.sqrt(numpy.diag(covs))
    if PLOT: 
        ax.axvline(c1, color='red',   linestyle=':', label=f'μ1 = {c1:.4f}± {errs[1]:.4f}')
        ypos = ax.get_ylim()[1] * 0.9

    if PM_TAG == "Long":
        xpos = 0.35
    elif PM_TAG == "Short":
        xpos = 0.45
    if PLOT:
        ax.plot(x_fit_data, y_fit_data, color='red', lw=2)
    if PLOT: 
        ax.text(
            xpos,
            ypos,
            f'μ = {pars[1]:.4f}± {errs[1]:.4f}',
            rotation=0,
            ha='center',
            va='bottom',
            color='red'
        )
    if not DEBUG_MODE:
        return [pars[1], errs[1], ScalingFactor]
    else:
        return [pars, errs, ScalingFactor, CE, numpy.array(xIC).astype(float), numpy.array(IC).astype(float)]

def GetAsymptoticPrMVoltage(
    ShortIC,
    LongIC,
    e,
    ANALYSIS_CONFIGURATION = DEFAULT_ANALYSIS_CONFIGURATION
):

    DRIFT_VELOCITY = 1.568
    DRIFT_TIME_SHORT = ANALYSIS_CONFIGURATION['ShortDrift'] / DRIFT_VELOCITY
    DRIFT_TIME_LONG = ANALYSIS_CONFIGURATION['LongDrift']  / DRIFT_VELOCITY

    # asymptotic charges
    ratio    = numpy.log(LongIC / ShortIC) / (DRIFT_TIME_LONG - DRIFT_TIME_SHORT)
    Q_abs_short = ShortIC * numpy.exp((DRIFT_TIME_SHORT + e) * ratio)
    Q_abs_long  = LongIC  * numpy.exp((DRIFT_TIME_LONG  + e) * ratio)

    return Q_abs_short, Q_abs_long

def GetLifetime_SinglePrM(
    ICPeak,
    ICPeak_Asymptotic,
    DRIFT_LENGTH = 200,     # mm
    DRIFT_VELOCITY = 1.547  # mm / us
):
    
    # drift time difference
    dt = DRIFT_LENGTH / DRIFT_VELOCITY

    # electron lifetime
    lifetime = dt / numpy.log(ICPeak_Asymptotic / ICPeak)

    return lifetime

def GetLifetime_DoublePrM(
    ICPeak_Short,
    ICPeak_Long,
    ICPeak_Short_err = None,
    ICPeak_Long_err = None,
    SHORT_DRIFT_LENGTH = 40,    # mm
    LONG_DRIFT_LENGTH = 500,    # mm
    DRIFT_VELOCITY = 1.547      # mm / us
):

    # drift time difference
    dt = (SHORT_DRIFT_LENGTH - LONG_DRIFT_LENGTH) / DRIFT_VELOCITY

    # electron lifetime
    lifetime = dt / numpy.log(ICPeak_Long / ICPeak_Short)

    if ICPeak_Short_err is None or ICPeak_Long_err is None:
        return lifetime

    # error on the lifetime
    lifetime_err = (
        numpy.abs(dt)
        / (numpy.log(ICPeak_Long / ICPeak_Short) ** 2)
        * numpy.sqrt(
            (ICPeak_Long_err / ICPeak_Long) ** 2
            + (ICPeak_Short_err / ICPeak_Short) ** 2
        )
    )

    return lifetime, lifetime_err