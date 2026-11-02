import numpy
import scipy

from pmana.purity.config import DEFAULT_ANALYSIS_CONFIGURATION, ResolveConfiguration

from pmana.utils.fitting import Gaus
from pmana.utils.io import ExtractSingleMeasurement

def ExtractICPeak(
    MeasurementPath,
    Timestamp = None,
    BACKGROUND=None,
    BKG_MODE=None,   # None | "subtract" | "add"
    PM_TAG = 'Long',
    SAVE_SPECTRA = False,
    ANALYSIS_CONFIGURATION = DEFAULT_ANALYSIS_CONFIGURATION,
    REBIN = 1,
    FIT_CONFIGURATION = 'triple',
    FIXSCALING = False,
    ax=None, PLOT=False
):

    """
        Input
        ---
        MeasurementPath : str
                          Path to data.

        PM_TAG : str, `'Long'` or `'Short'`
                 What Pr.M. to process, with varying analysis configurations.

        SAVE_SPECTRA : bool
                       Whether to save also the IC spectra to dataframe.

        CALIBRATION_FACTORS : dict
                              Mapping between channels and their calibration factors.
                              Look in `pmana.purity.config` for defaults.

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
           "The PM_TAG you used is not supported. Use 'Long' or 'Short'."

    # get data
    Data = ExtractSingleMeasurement(
        MeasurementPath,
        IS_CSV = True,
        COL_NAMES = ['binCenter', 'F1', 'F2', 'F3', 'F4'],
        DELIMITER = ','
    )
    #rebin data
    import pmana
    Data = [pmana.utils.anatestdata.rebin_by_factor(d, factor=REBIN) for d in Data]
    print(f'Analyzing {MeasurementPath}...')

        # --- background handling ---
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

    # get inner anode
    CH_INNER = ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Channel']
    Interp = scipy.interpolate.interp1d(diff_list[CH_INNER]['BinCenter'], diff_list[CH_INNER]['Population'], kind='linear', bounds_error=False, fill_value=0)
    yInner = Interp(diff_list[CH_INNER]['BinCenter'] / ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration'])   
    #print('yInner',yInner)
    # get outer anode
    CH_OUTER = ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Channel']
    Interp = scipy.interpolate.interp1d(diff_list[CH_OUTER]['BinCenter'], diff_list[CH_OUTER]['Population'], kind='linear', bounds_error=False, fill_value=0)
    yOuter = Interp(diff_list[CH_OUTER]['BinCenter'] / ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration'])     
    print(f'{PM_TAG}inner calib',ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration'])
    print(f'{PM_TAG}outer calib',ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration'])
    # identify the Compton edge on the outer channel
    COMPTON_SEARCH_LIMITS = ANALYSIS_CONFIGURATION[f'ComptonSearchLimits']
    ComptonEdgeIdx = numpy.argmax(yOuter[(diff_list[CH_OUTER]['BinCenter'] > COMPTON_SEARCH_LIMITS[0]) & (diff_list[CH_OUTER]['BinCenter'] < COMPTON_SEARCH_LIMITS[1])]) + numpy.where(diff_list[CH_OUTER]['BinCenter'] > COMPTON_SEARCH_LIMITS[0])[0][0]
    ComptonEdge = diff_list[CH_OUTER]['BinCenter'].iloc[ComptonEdgeIdx]
    #print('ComptonEdge',ComptonEdge)
    # identify the valley before the Compton edge
    MIN_COMPTON_SEARCH_LOW_LIM = ANALYSIS_CONFIGURATION[f'MinComptonSearchLowLimit']
    MinimumComptonIdx = numpy.argmin(yOuter[(diff_list[CH_OUTER]['BinCenter'] > MIN_COMPTON_SEARCH_LOW_LIM) & (diff_list[CH_OUTER]['BinCenter'] < ComptonEdge)]) + numpy.where(Data[CH_OUTER]['BinCenter'] > MIN_COMPTON_SEARCH_LOW_LIM)[0][0]
    MinimumComptonEdge = diff_list[CH_OUTER]['BinCenter'][MinimumComptonIdx]
    #print('MinimumComptonEdge',MinimumComptonEdge)
    # identify the rising edge of the Compton edge
    MiddleComptonEdgeIdx = int((MinimumComptonIdx + ComptonEdgeIdx) / 2)
    MiddleComptonEdge = diff_list[CH_OUTER]['BinCenter'][MiddleComptonEdgeIdx]
    #print('MiddleComptonEdge',MiddleComptonEdge)
    # normalize the outer spectrum on the inner spectrum, based on the chosen mode...
    # bc_outer = diff_list[CH_OUTER]['BinCenter']
    # if ax is None:
    #     import matplotlib.pyplot as plt
    #     fig, ax = plt.subplots(figsize=(7,4))

    # ax.step(
    #     bc_outer,
    #     yOuter,
    #     label='Outer spectrum',
    #     color='C1'
    # )

    # ax.axvline(
    #     ComptonEdge,
    #     color='red',
    #     linestyle='--',
    #     label=f'Compton edge = {MiddleComptonEdge:.3f}'
    # )

    # ax.set_xlabel("Pulse height [V]")
    # ax.set_ylabel("Amplitude")
    # ax.set_title(f"{PM_TAG} Outer spectrum")

    # ax.legend()
    # ax.grid(alpha=0.4)
    MODE = ANALYSIS_CONFIGURATION[f'ComptonMode']
    match MODE:
        case 'rising':
            yComptonEdge_Outer = numpy.mean(yOuter[(diff_list[CH_OUTER]['BinCenter'] > MiddleComptonEdge - 0.025) & (diff_list[CH_OUTER]['BinCenter'] < MiddleComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(diff_list[CH_INNER]['BinCenter'] > MiddleComptonEdge - 0.025) & (diff_list[CH_INNER]['BinCenter'] < MiddleComptonEdge + 0.025)])
        case 'min':
            yComptonEdge_Outer = numpy.mean(yOuter[(diff_list[CH_OUTER]['BinCenter'] > MinimumComptonEdge - 0.025) & (diff_list[CH_OUTER]['BinCenter'] < MinimumComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(diff_list[CH_INNER]['BinCenter'] > MinimumComptonEdge - 0.025) & (diff_list[CH_INNER]['BinCenter'] < MinimumComptonEdge + 0.025)])
        case 'max':
            yComptonEdge_Outer = numpy.mean(yOuter[(diff_list[CH_OUTER]['BinCenter'] > ComptonEdge - 0.025) & (diff_list[CH_OUTER]['BinCenter'] < ComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(diff_list[CH_INNER]['BinCenter'] > ComptonEdge - 0.025) & (diff_list[CH_INNER]['BinCenter'] < ComptonEdge + 0.025)])
        case _:
            print("Unavailable option, falling back to `rising`.")
            yComptonEdge_Outer = numpy.mean(yOuter[(diff_list[CH_OUTER]['BinCenter'] > MiddleComptonEdge - 0.025) & (diff_list[CH_OUTER]['BinCenter'] < MiddleComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(diff_list[CH_INNER]['BinCenter'] > MiddleComptonEdge - 0.025) & (diff_list[CH_INNER]['BinCenter'] < MiddleComptonEdge + 0.025)])
    #print('yComptonEdge_Inner',yComptonEdge_Inner)
    #print('yComptonEdge_Outer',yComptonEdge_Outer)
    ScalingFactor = yComptonEdge_Inner / yComptonEdge_Outer 
    print('ScalingFactor',ScalingFactor)

    #hardcode scaling factor for Long
    if PM_TAG == "Long" and FIXSCALING == True:
        ScalingFactor = 1.2

    # equalize x axis
    xLow = numpy.max([numpy.min(diff_list[CH_INNER]['BinCenter']), numpy.min(diff_list[CH_OUTER]['BinCenter'])])
    xHigh = numpy.min([numpy.max(diff_list[CH_INNER]['BinCenter']), numpy.max(diff_list[CH_OUTER]['BinCenter'])])

    # get difference between inner spectrum and normalized outer spectrum
    xIC = diff_list[CH_INNER]['BinCenter'][(diff_list[CH_INNER]['BinCenter'] > xLow) & (diff_list[CH_INNER]['BinCenter'] < xHigh)]
    IC = yInner[(diff_list[CH_INNER]['BinCenter'] > xLow) & (diff_list[CH_INNER]['BinCenter'] < xHigh)] - yOuter[(diff_list[CH_OUTER]['BinCenter'] > xLow) & (diff_list[CH_OUTER]['BinCenter'] < xHigh)] * ScalingFactor
    IC[IC < 0] = 0.
    print("IC max:", IC.max())
    # extract IC peak
    IC_PEAK_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}ICPeakSearchLimits']
    IC_Pos_Idx = numpy.where((xIC >= IC_PEAK_LIMITS[0]) & (xIC <= IC_PEAK_LIMITS[1]))[0][numpy.argmax(IC[(xIC >= IC_PEAK_LIMITS[0]) & (xIC <= IC_PEAK_LIMITS[1])])]
    IC_Pos = xIC.iloc[IC_Pos_Idx] 
    print('IC_Pos',IC_Pos)
    # fit the IC peak around the identified max
    GAUS_FIT_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}GausFitLimits']
    mask = (xIC > IC_Pos - GAUS_FIT_LIMITS[0]) & \
       (xIC < IC_Pos + GAUS_FIT_LIMITS[1])

    x_fit_data = xIC[mask]
    y_fit_data = IC[mask]
    #PLOT
    #if "2026_Mar_06_19_43" in str(MeasurementPath):
    if True:

        import matplotlib.pyplot as plt

        if PLOT:
            if ax is None:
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

        #ax.legend()
            ax.grid(alpha=0.4)
            if PM_TAG == "Long":
                ax.set_xlim(0.1,0.7)
            elif PM_TAG == "Short":
                ax.set_xlim(0.1,0.7)

    

    import numpy as np
    # print("\n--- FIT DEBUG ---")
    # print("len(x_fit_data):", len(x_fit_data))
    # print("y_fit_data min/max:", np.min(y_fit_data), np.max(y_fit_data))
    # print("any NaN:", not np.isfinite(y_fit_data).all())
    # print("all zero:", np.all(y_fit_data == 0))
    # ---- SAFETY CHECKS ----
    if len(x_fit_data) < 5:
        return [numpy.nan]*4

    if not numpy.isfinite(y_fit_data).all():
        return [numpy.nan]*4

    if numpy.all(y_fit_data == 0):
        return [numpy.nan]*4
    try:
        if(FIT_CONFIGURATION == 'single'):
            pars, covs = scipy.optimize.curve_fit(
                Gaus, 
                x_fit_data,
                y_fit_data,
                p0=(IC[IC_Pos_Idx], xIC[IC_Pos_Idx], 0.1),
                maxfev=3000
            )
        else: 
            pars, covs = scipy.optimize.curve_fit(
                TripleGaus,
                x_fit_data,
                y_fit_data,
                p0=(IC[IC_Pos_Idx], xIC[IC_Pos_Idx], 0.1),
                maxfev=2000   # increase a bit (more complex model)
            )
    except RuntimeError:
        return [numpy.nan]*4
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
        ax.text(
            xpos,
            ypos,
            f'μ = {pars[1]:.4f}± {errs[1]:.4f}',
            rotation=0,
            ha='center',
            va='bottom',
            color='red'
        )
    
    # --- choose model ---
    fit_func = Gaus if FIT_CONFIGURATION == 'single' else TripleGaus

    # --- generate smooth curve ---
    x_fit_data = numpy.linspace(x_fit_data.min(), x_fit_data.max(), 300)
    y_fit = fit_func(x_fit_data, *pars)

    # --- plot ---
    if PLOT:
        ax.plot(x_fit_data, y_fit, color='red', lw=2, label=f'Fit ({FIT_CONFIGURATION})')

    print('NO background peak',m2)
    if not SAVE_SPECTRA:
        return [pars[1], errs[1], ScalingFactor, MiddleComptonEdge]
    else:
        return [pars[1], errs[1], ScalingFactor, MiddleComptonEdge, numpy.array(xIC).astype(float), numpy.array(IC).astype(float)]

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
    lifetime_err = abs(dt) \
        / (numpy.log(ICPeak_Long / ICPeak_Short)**2)  \
        * numpy.sqrt(
            pow(ICPeak_Long_err / ICPeak_Long, 2) +
            pow(ICPeak_Short_err / ICPeak_Short, 2)
        )

    return lifetime, lifetime_err

def TripleGaus(x, m1, m2, m3):
    return m1 * (
        numpy.exp(-(x - m2)**2 / (m3**2)) +
        0.262 * numpy.exp(-(x - m2 * 1.0747)**2 / (m3**2)) +
        0.077 * numpy.exp(-(x - m2 * 1.0861)**2 / (m3**2))
    )