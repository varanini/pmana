import numpy
import scipy
import pmana
import matplotlib.pyplot as plt

from pmana.purity.config import DEFAULT_ANALYSIS_CONFIGURATION, ResolveConfiguration

from pmana.utils.fitting import Gaus, TripleGaus, TripleGausConst
from pmana.utils.io import ExtractSingleMeasurement

def ExtractICPeak(
    MeasurementPath,
    Data=None,
    BACKGROUND=None,
    COLDBOX = False,
    BKG_MODE=None,   # None | "subtract" | "add"
    Timestamp = None,
    PM_TAG = 'Long',
    DEBUG_MODE = False,
    ANALYSIS_CONFIGURATION = DEFAULT_ANALYSIS_CONFIGURATION,
    REBIN = 1,
    PLOT = False,
    IS_CSV = True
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
    # print("extractICpeak",Timestamp)
    ReferenceIntegral=70000
    if Timestamp is not None and COLDBOX == True:
        ANALYSIS_CONFIGURATION = ResolveConfiguration(ANALYSIS_CONFIGURATION, Timestamp)

    # verify Pr.M. tag
    assert PM_TAG == 'Long' or PM_TAG == 'Short', \
           "The `PM_TAG` you used is not supported. Use `'Long'` or `'Short'`."

    # get data only if not supplied directly
    if Data is None:

        if MeasurementPath is None:
            raise ValueError(
                "Must provide either MeasurementPath or Data"
            )

        if IS_CSV:

            Data = ExtractSingleMeasurement(
                MeasurementPath,
                IS_CSV=True,
                COL_NAMES=['binCenter', 'F1', 'F2', 'F3', 'F4'],
                DELIMITER=','
            )

        else:

            Data = ExtractSingleMeasurement(
                MeasurementPath,
                IS_CSV=False,
                COL_NAMES=['BinCenter', 'Population'],
                DELIMITER=','
            )

    else:

        # avoid modifying caller's spectra
        Data = [d.copy() for d in Data]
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

    
    # print(f'[{PM_TAG}] Analyzing {MeasurementPath}...')
    # print(f'[{PM_TAG}] Calibration is {ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration']} on inner and {ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration']} on outer.')
    CH_INNER = ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Channel']
    CH_OUTER = ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Channel']
    
    CH_INNER = ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Channel']
    CH_OUTER = ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Channel']

    CALIBRATION_START = ANALYSIS_CONFIGURATION.get(
        f'{PM_TAG}CalibrationStart',
        None
    )

    calibration_active = (
        CALIBRATION_START is None
        or Timestamp is None
        or Timestamp >= CALIBRATION_START
    )

    if calibration_active:

        Data[CH_INNER]['BinCenter'] = (
            Data[CH_INNER]['BinCenter']
            / ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration']
        )

        Data[CH_OUTER]['BinCenter'] = (
            Data[CH_OUTER]['BinCenter']
            / ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration']
        )

    # get inner anode
    xInner = Data[CH_INNER]['BinCenter'].to_numpy()
    xOuter = Data[CH_OUTER]['BinCenter'].to_numpy()

    yInner = Data[CH_INNER]['Population'].to_numpy()
    yOuter = Data[CH_OUTER]['Population'].to_numpy()

    # Maximum of the inner spectrum
    InnerMaxIdx = numpy.nanargmax(yInner)
    InnerMaxHeight = yInner[InnerMaxIdx]
   
    InnerMaxPosition = xInner[InnerMaxIdx]

    print(
            f"{Timestamp} {PM_TAG}: CHECKING max(yInner) = {numpy.max(yInner):.1f}"
        )
    # Reject only Short PrM spectra above threshold
    SHORT_MAX_THRESHOLD = ANALYSIS_CONFIGURATION.get('ShortMaxThreshold', 1000)

    if (
        SHORT_MAX_THRESHOLD is not None
        and PM_TAG == "Short"
        and InnerMaxHeight > SHORT_MAX_THRESHOLD
    ):

        print(
            f"REJECTED: {Timestamp} "
            f"{PM_TAG} max(yInner) = {InnerMaxHeight:.0f} "
            f"> {SHORT_MAX_THRESHOLD}"
        )

        if not DEBUG_MODE:
            return [
                -1,                 # IC peak
                -1,                 # IC peak error
                -1,                 # scaling factor
                -1,                 # constant
                -1,                 # integral
                -1,                 # Compton edge
                InnerMaxHeight,     # actual spectrum maximum
                InnerMaxPosition,   # position of maximum
                -1,                 # escale
                -1                  # chi2 (Compton region)
            ]
        else:
            return [
                numpy.full(4, numpy.nan),   # pars (A, mu, sigma, baseline)
                numpy.full(4, numpy.nan),   # errs
                -1,                          # ScalingFactor
                -1,                          # CE
                numpy.array([]),             # xIC
                numpy.array([])              # IC
            ]

    # identify the Compton edge on the outer channel
    COMPTON_SEARCH_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}ComptonSearchLimits']
    # print('COMPTON SEARCH LIMITS',COMPTON_SEARCH_LIMITS)
    mask = (xOuter > COMPTON_SEARCH_LIMITS[0]) & (xOuter < COMPTON_SEARCH_LIMITS[1])
    indices = numpy.where(mask)[0]
    ComptonEdgeIdx = indices[numpy.argmax(yOuter[mask])]
    ComptonEdge = xOuter[ComptonEdgeIdx]

    

    # identify the valley before the Compton edge
    MIN_COMPTON_SEARCH_LOW_LIM = ANALYSIS_CONFIGURATION[f'{PM_TAG}MinComptonSearchLowLimit']
    # print('after iloc',MIN_COMPTON_SEARCH_LOW_LIM,ComptonEdge)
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
        case 'chi2':

            # Compton region over which the spectra are compared
            x_min = MinimumComptonEdge
            x_max = ComptonEdge

            # Interpolate outer spectrum onto inner binning
            interp_outer = scipy.interpolate.interp1d(
                xOuter,
                yOuter,
                bounds_error=False,
                fill_value=numpy.nan
            )

            yOuter_on_inner = interp_outer(xInner)

            # Select Compton region
            mask_chi2 = (
                (xInner >= x_min) &
                (xInner <= x_max) &
                numpy.isfinite(yOuter_on_inner)
            )

            inner = yInner[mask_chi2]
            outer = yOuter_on_inner[mask_chi2]

            # Chi2 as a function of normalization factor
            def chi2(scale):

                variance = inner + scale**2 * outer

                valid = variance > 0

                return numpy.sum(
                    (inner[valid] - scale * outer[valid])**2
                    / variance[valid]
                )

            # Find normalization factor minimizing chi2
            result = scipy.optimize.minimize_scalar(
                chi2,
                bounds=(0.1, 10.0),
                method='bounded'
            )

            ScalingFactor = result.x

            chi2_min = result.fun
            ndof = numpy.sum(mask_chi2) - 1

            CE = MiddleComptonEdge

            # print(
            #     f"[{PM_TAG}] Chi2 normalization:"
            #     f" scale = {ScalingFactor:.5f},"
            #     f" chi2 = {chi2_min:.2f},"
            #     f" ndof = {ndof},"
            #     f" chi2/ndof = {chi2_min/ndof:.2f}"
            # )

        case 'chi2scale':

            # Compton region over which the spectra are compared
            x_min = MinimumComptonEdge
            x_max = ComptonEdge

            # Interpolate outer spectrum on its own (already
            # Outer{PM_TAG}Calibration-corrected) axis. `escale` fits a
            # *residual* energy-axis correction on top of that.
            interp_outer = scipy.interpolate.interp1d(
                xOuter,
                yOuter,
                bounds_error=False,
                fill_value=numpy.nan
            )

            # Compton region on the inner axis (fixed, doesn't move with escale)
            mask_chi2 = (
                (xInner >= x_min) &
                (xInner <= x_max)
            )

            inner = yInner[mask_chi2]
            x_region = xInner[mask_chi2]

            # How much residual gain mismatch is physically expected on
            # top of Outer{PM_TAG}Calibration; regularizes escale so
            # scale/escale don't trade off against each other unbounded.
            ESCALE_PRIOR_SIGMA = 0.05

            # Chi2 as a function of (amplitude scale, energy-axis scale)
            def chi2scale(params):

                scale, escale = params

                outer = interp_outer(x_region / escale)

                finite = numpy.isfinite(outer)

                variance = inner[finite] + scale**2 * outer[finite]

                valid = variance > 0

                data_term = numpy.sum(
                    (inner[finite][valid] - scale * outer[finite][valid])**2
                    / variance[valid]
                )

                prior_term = ((escale - 1.0) / ESCALE_PRIOR_SIGMA) ** 2

                return data_term + prior_term

            # Find (scale, escale) minimizing chi2
            result = scipy.optimize.minimize(
                chi2scale,
                x0=[1.0, 1.0],
                bounds=[(0.1, 10.0), (0.5, 2.0)],
                method='L-BFGS-B'
            )

            ScalingFactor, EnergyScaleCorrection = result.x

            chi2_min = result.fun
            ndof = numpy.sum(mask_chi2) - 2

            CE = MiddleComptonEdge

            if ScalingFactor >= 9.9:
                print(
                    f"[{PM_TAG}] scale hit upper bound: "
                    f"scale={ScalingFactor:.3f}, "
                    f"escale={EnergyScaleCorrection:.3f}, "
                    f"success={result.success}, message={result.message}"
                )

            # print(
            #     f"[{PM_TAG}] Chi2 normalization:"
            #     f" scale = {ScalingFactor:.5f},"
            #     f" escale = {EnergyScaleCorrection:.5f},"
            #     f" chi2 = {chi2_min:.2f},"
            #     f" ndof = {ndof},"
            #     f" chi2/ndf = {chi2_min/ndof:.2f}"
            # )

        case 'rising':
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > MiddleComptonEdge - 0.025) & (xOuter < MiddleComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > MiddleComptonEdge - 0.025) & (xInner < MiddleComptonEdge + 0.025)])
            mask_inner = (
                (xInner > MiddleComptonEdge - 0.025) &
                (xInner < MiddleComptonEdge + 0.025)
            )
            # print("MinimumComptonEdge =", MinimumComptonEdge)
            # print("ComptonEdgeIdx =", ComptonEdgeIdx)
            # print("MiddleComptonEdge =", MiddleComptonEdge)
            # print("selected bins =", numpy.sum(mask_inner))

            # print(xInner[mask_inner])
            # #print(yInner[mask_inner])
            # print(yInner)
            CE = MiddleComptonEdge
            ScalingFactor = yComptonEdge_Inner / yComptonEdge_Outer 
        case 'min':
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > MinimumComptonEdge - 0.025) & (xOuter < MinimumComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > MinimumComptonEdge - 0.025) & (xInner < MinimumComptonEdge + 0.025)])
            CE = MinimumComptonEdge
            ScalingFactor = yComptonEdge_Inner / yComptonEdge_Outer 
        case 'max':
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > ComptonEdge - 0.025) & (xOuter < ComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > ComptonEdge - 0.025) & (xInner < ComptonEdge + 0.025)])
            CE = ComptonEdge
            ScalingFactor = yComptonEdge_Inner / yComptonEdge_Outer 
        case _:
            print("Unavailable option, falling back to `rising`.")
            yComptonEdge_Outer = numpy.mean(yOuter[(xOuter > MiddleComptonEdge - 0.025) & (xOuter < MiddleComptonEdge + 0.025)])
            yComptonEdge_Inner = numpy.mean(yInner[(xInner > MiddleComptonEdge - 0.025) & (xInner < MiddleComptonEdge + 0.025)])
            CE = MiddleComptonEdge
    

    # escale and chi2_min only exist for 'chi2scale'/'chi2'; default them
    # for the other modes so the return signature is always consistent
    if MODE != 'chi2scale':
        EnergyScaleCorrection = 1.0

    if MODE not in ('chi2', 'chi2scale'):
        chi2_min = numpy.nan
    # if there's an external scale factor, use that instead...
    if ANALYSIS_CONFIGURATION[f'ExternalScaleFactor{PM_TAG}Mode']:
        ScalingFactor = ANALYSIS_CONFIGURATION[f'ExternalScaleFactor{PM_TAG}']

    # logging...
    # print(f"[{PM_TAG}] compton edge position is {ComptonEdge}." )
    # print(f"[{PM_TAG}] minimum edge position is {MinimumComptonEdge}." )
    # print(f"[{PM_TAG}] middle edge position is {MiddleComptonEdge}." )

    # print(f"[{PM_TAG}] Inner/outer scale factor is {ScalingFactor}." )
    # print("len xInner", len(xInner))
    # print("len xOuter", len(xOuter))

    # print("xInner head")
    # print(xInner[:10])

    # print("xOuter head")
    # print(xOuter[:10])

    # print("yInner head")
    # print(yInner[:10])

    # print("yOuter head")
    # print(yOuter[:10])
    # equalize x axis
    xLow = numpy.max([numpy.min(xInner), numpy.min(xOuter)])
    xHigh = numpy.min([numpy.max(xInner), numpy.max(xOuter)])
    # print('xlow',xLow,'xhigh',xHigh)
    # get difference between inner spectrum and normalized outer spectrum
    InterpOuter = scipy.interpolate.interp1d(xOuter, yOuter, bounds_error=False, fill_value=0)
    yOuter_interp = InterpOuter(xInner)
    mask = (xInner > xLow) & (xInner < xHigh)
    xIC = xInner[mask]
    IC = yInner[mask] - yOuter_interp[mask] * ScalingFactor
    IC_Integral = numpy.sum(IC)

    #IC *= ReferenceIntegral / IC_Integral
    #IC[IC < 0] = 0.

    # normalize outer spectrum
    yOuter_norm = yOuter_interp * ScalingFactor

    # difference spectrum
    diff = yInner[mask] - yOuter_norm[mask]

    # optional normalization for display
    norm = numpy.max(yInner[mask])

    mask_high = xIC > 0.4

    max_after_04 = numpy.max(IC[mask_high])

    mask_low = xIC < 0.4

    max_before_04 = numpy.max(IC[mask_low])


    # print(
    #     f"MASK PEAK {Timestamp}  "
    #     f"max(IC[x>0.4]) = {max_after_04:.1f}"
    # )

    if max_after_04 < 500 and max_before_04 > 10000:
        print(f"BAD SPECTRUM: {MeasurementPath}")   

    if PLOT:
        fig, ax = plt.subplots(figsize=(7,4))


        ax.step(Data[CH_INNER]['BinCenter'], yInner)
        ax.step(Data[CH_OUTER]['BinCenter'], yOuter * ScalingFactor)
        ax.step(xIC, IC)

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
        # ax.set_title(
        #     f"{PM_TAG} PrM — {Timestamp.strftime('%Y-%m-%d %H:%M')}"
        # )

    # --- plot ---

    #ax.legend()
    if PLOT:
        ax.grid(alpha=0.4)
        if PM_TAG == "Long":
            ax.set_xlim(0.1,1.7)
        elif PM_TAG == "Short":
            ax.set_xlim(0.1,1.7)

    # extract IC peak, excluding the known test-pulse region
    IC_PEAK_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}ICPeakSearchLimits']
    TEST_PULSE_EXCLUDE = ANALYSIS_CONFIGURATION.get(f'{PM_TAG}TestPulseExclude', None)

    search_mask = (xIC >= IC_PEAK_LIMITS[0]) & (xIC <= IC_PEAK_LIMITS[1])

    if TEST_PULSE_EXCLUDE is not None:
        search_mask &= ~(
            (xIC >= TEST_PULSE_EXCLUDE[0]) &
            (xIC <= TEST_PULSE_EXCLUDE[1])
        )

    # Reject measurements where there's no real signal outside the
    # test-pulse region — only noise/nothing below the exclusion band
    MIN_PEAK_COUNTS = ANALYSIS_CONFIGURATION.get(f'{PM_TAG}MinPeakCounts', 0)

    if not numpy.any(search_mask) or numpy.max(IC[search_mask]) <= MIN_PEAK_COUNTS:

        print(
            f"REJECTED: {Timestamp} "
            f"{PM_TAG} no signal found outside test-pulse region "
            f"(max in search window = "
            f"{numpy.max(IC[search_mask]) if numpy.any(search_mask) else float('nan'):.1f})"
        )
        if DEBUG_MODE:
            return [
                numpy.full(n_pars, numpy.nan),   # pars
                numpy.full(n_pars, numpy.nan),   # errs
                ScalingFactor,                   # or numpy.nan if not defined yet
                numpy.nan,                       # CE / edge
                numpy.array([]),                 # xIC
                numpy.array([]),                 # IC
            ]
        
        return [
            -1, -1, -1, -1, -1, -1,
            InnerMaxHeight,
            InnerMaxPosition,
            -1, -1
        ]

    IC_Pos_Idx = numpy.where(search_mask)[0][numpy.argmax(IC[search_mask])]
    IC_Pos = xIC[IC_Pos_Idx]

    if PLOT:
        ax.axvline(
            IC_Pos,
            color='orange',
            lw=2,
            ls='--',
            label=f'Peak search max = {IC_Pos:.3f} V'
        )

    # fit the IC peak around the identified max
    ICFitFunction = ANALYSIS_CONFIGURATION[f'ICFitter']
    GAUS_FIT_LIMITS = ANALYSIS_CONFIGURATION[f'{PM_TAG}GausFitLimits']
    # print('peak search limits',IC_PEAK_LIMITS)
    x_fit_data=xIC[(xIC > IC_Pos - GAUS_FIT_LIMITS[0]) & (xIC < IC_Pos + GAUS_FIT_LIMITS[1])]
    y_fit_data=IC[(xIC > IC_Pos - GAUS_FIT_LIMITS[0]) & (xIC < IC_Pos + GAUS_FIT_LIMITS[1])]

    try:
        pars, covs = scipy.optimize.curve_fit(
            TripleGausConst,
            x_fit_data,
            y_fit_data,
            p0=(
                IC[IC_Pos_Idx],   # A
                xIC[IC_Pos_Idx],  # mu
                0.1,              # sigma
                0.0,              # baseline
            ),
            # bounds=(
            #     [0, 0, 0, 0],
            #     [numpy.inf, numpy.inf, numpy.inf, numpy.inf]
            # )
        )
        errs = numpy.sqrt(numpy.diag(covs))
    except RuntimeError:
        print(f"Catched a fit failure in {MeasurementPath}. Please look into it.")
        pars = numpy.ones(4)
        errs = numpy.ones(4)
        covs = numpy.ones(4)
    m1, m2, m3, m4 = pars
    #m1, m2, m3 = pars

    # centers
    c1 = m2
    c2 = m2 * 1.0747
    c3 = m2 * 1.0861
        # components
    g1 = m1 * numpy.exp(-(x_fit_data - c1)**2 / (2 * m3**2))
    g2 = m1 * 0.262 * numpy.exp(-(x_fit_data - c2)**2 / (2 * m3**2))
    g3 = m1 * 0.077 * numpy.exp(-(x_fit_data - c3)**2 / (2 * m3**2))

    fit_total = g1 + g2 + g3 + m4
 
    if PLOT:
        ax.plot(x_fit_data, g1, '--', color='blue',   label='Main Gaussian')
        ax.plot(x_fit_data, g2, '--', color='green',  label='2nd Gaussian')
        ax.plot(x_fit_data, g3, '--', color='purple', label='3rd Gaussian')
        ax.plot(
            x_fit_data,
            numpy.full_like(x_fit_data, m4),
            '--',
            color='brown',
            label=f'Background = {m4:.1f}'
        )
    errs = numpy.sqrt(numpy.diag(covs))
    if PLOT: 
        ax.axvline(c1, color='red',   linestyle=':', label=f'μ1 = {c1:.4f}± {errs[1]:.4f}')
        ypos = ax.get_ylim()[1] * 0.9

    if PM_TAG == "Long":
        xpos = 0.35
    elif PM_TAG == "Short":
        xpos = 0.45
    if PLOT:
        ax.plot(x_fit_data, fit_total, color='red', lw=2)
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
        return [
            pars[1],
            errs[1],
            ScalingFactor,
            m4,
            IC_Integral,
            CE,
            InnerMaxHeight,
            InnerMaxPosition,
            EnergyScaleCorrection,
            chi2_min
        ]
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
    dt1 = DRIFT_LENGTH / 1.538
    dt2 = DRIFT_LENGTH / 1.635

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


    ICPeak_Short = numpy.asarray(ICPeak_Short, dtype=float)
    ICPeak_Long = numpy.asarray(ICPeak_Long, dtype=float)

    ICPeak_Short_err = numpy.asarray(ICPeak_Short_err, dtype=float)
    ICPeak_Long_err = numpy.asarray(ICPeak_Long_err, dtype=float)

    # drift time difference
    dt = (SHORT_DRIFT_LENGTH - LONG_DRIFT_LENGTH) / DRIFT_VELOCITY

    print('attenuation',ICPeak_Long / ICPeak_Short)
    # electron lifetime
    lifetime = dt / numpy.log(ICPeak_Long / ICPeak_Short)

    if ICPeak_Short_err is None or ICPeak_Long_err is None:
        return lifetime
    print('dt',dt,'log attenuation',numpy.log(ICPeak_Long / ICPeak_Short))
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

def CalibrateLifetimeAgainstUV(
    ICPeak_Short,
    ICPeak_Long,
    ICPeak_Short_err = None,
    ICPeak_Long_err = None,
    SHORT_DRIFT_LENGTH = 40,    # mm
    LONG_DRIFT_LENGTH = 500,    # mm
    DRIFT_VELOCITY = 1.547,     # mm / us
    UVLIFETIME = 20 # ms
):
    print(type(ICPeak_Short))
    print(type(ICPeak_Long))

    print(ICPeak_Short.dtype)
    print(ICPeak_Long.dtype)

    ICPeak_Short = numpy.asarray(ICPeak_Short, dtype=float)
    ICPeak_Long = numpy.asarray(ICPeak_Long, dtype=float)

    ICPeak_Short_err = numpy.asarray(ICPeak_Short_err, dtype=float)
    ICPeak_Long_err = numpy.asarray(ICPeak_Long_err, dtype=float)

    # drift time difference
    dt = (SHORT_DRIFT_LENGTH - LONG_DRIFT_LENGTH) / DRIFT_VELOCITY

    # calibration factor determined with UV 
    calfactor = ICPeak_Short / ICPeak_Long * numpy.exp(UVLIFETIME/dt)
    print('ratio',ICPeak_Short / ICPeak_Long)
    print('exp',numpy.exp(UVLIFETIME/dt))
    

    return calfactor
def ExtractICPeakFromData(
    Data,
    PM_TAG='Long',
    ANALYSIS_CONFIGURATION=DEFAULT_ANALYSIS_CONFIGURATION,
    PLOT=True
):

    # channels
    CH_INNER = ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Channel']
    CH_OUTER = ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Channel']

    # make copies so original data are untouched
    Data = [d.copy() for d in Data]

    # apply calibration
    Data[CH_INNER]['BinCenter'] /= (
        ANALYSIS_CONFIGURATION[f'Inner{PM_TAG}Calibration']
    )

    Data[CH_OUTER]['BinCenter'] /= (
        ANALYSIS_CONFIGURATION[f'Outer{PM_TAG}Calibration']
    )

    # spectra
    xInner = Data[CH_INNER]['BinCenter'].to_numpy()
    yInner = Data[CH_INNER]['Population'].to_numpy()

    xOuter = Data[CH_OUTER]['BinCenter'].to_numpy()
    yOuter = Data[CH_OUTER]['Population'].to_numpy()


    # --------------------------------------------------
    # Compton edge search
    # --------------------------------------------------

    COMPTON_SEARCH_LIMITS = (
        ANALYSIS_CONFIGURATION[f'{PM_TAG}ComptonSearchLimits']
    )

    mask = (
        (xOuter > COMPTON_SEARCH_LIMITS[0]) &
        (xOuter < COMPTON_SEARCH_LIMITS[1])
    )

    indices = numpy.where(mask)[0]

    ComptonEdgeIdx = indices[
        numpy.argmax(yOuter[mask])
    ]

    ComptonEdge = xOuter[ComptonEdgeIdx]

    MIN_COMPTON_SEARCH_LOW_LIM = (
        ANALYSIS_CONFIGURATION[
            f'{PM_TAG}MinComptonSearchLowLimit'
        ]
    )

    mask = (
        (xOuter > MIN_COMPTON_SEARCH_LOW_LIM) &
        (xOuter < ComptonEdge)
    )

    indices = numpy.where(mask)[0]

    MinimumComptonIdx = indices[
        numpy.argmin(yOuter[mask])
    ]

    MiddleComptonEdgeIdx = (
        MinimumComptonIdx + ComptonEdgeIdx
    ) // 2

    MiddleComptonEdge = (
        xOuter[MiddleComptonEdgeIdx]
    )

    # scaling factor
    yComptonEdge_Outer = numpy.mean(
        yOuter[
            (xOuter > MiddleComptonEdge - 0.025) &
            (xOuter < MiddleComptonEdge + 0.025)
        ]
    )

    yComptonEdge_Inner = numpy.mean(
        yInner[
            (xInner > MiddleComptonEdge - 0.025) &
            (xInner < MiddleComptonEdge + 0.025)
        ]
    )

    ScalingFactor = (
        yComptonEdge_Inner /
        yComptonEdge_Outer
    )

    # --------------------------------------------------
    # Build IC spectrum
    # --------------------------------------------------

    xLow = max(
        numpy.min(xInner),
        numpy.min(xOuter)
    )

    xHigh = min(
        numpy.max(xInner),
        numpy.max(xOuter)
    )

    InterpOuter = scipy.interpolate.interp1d(
        xOuter,
        yOuter,
        bounds_error=False,
        fill_value=0
    )

    yOuterInterp = InterpOuter(xInner)

    mask = (
        (xInner > xLow) &
        (xInner < xHigh)
    )

    xIC = xInner[mask]

    IC = (
        yInner[mask]
        - ScalingFactor * yOuterInterp[mask]
    )

    IC[IC < 0] = 0

    # --------------------------------------------------
    # Peak search
    # --------------------------------------------------

    IC_PEAK_LIMITS = (
        ANALYSIS_CONFIGURATION[
            f'{PM_TAG}ICPeakSearchLimits'
        ]
    )

    peak_mask = (
        (xIC >= IC_PEAK_LIMITS[0]) &
        (xIC <= IC_PEAK_LIMITS[1])
    )

    IC_Pos_Idx = numpy.where(
        peak_mask
    )[0][
        numpy.argmax(IC[peak_mask])
    ]

    IC_Pos = xIC[IC_Pos_Idx]

    # --------------------------------------------------
    # Triple Gaussian fit
    # --------------------------------------------------

    GAUS_FIT_LIMITS = (
        ANALYSIS_CONFIGURATION[
            f'{PM_TAG}GausFitLimits'
        ]
    )

    fit_mask = (
        (xIC > IC_Pos - GAUS_FIT_LIMITS[0]) &
        (xIC < IC_Pos + GAUS_FIT_LIMITS[1])
    )

    x_fit_data = xIC[fit_mask]
    y_fit_data = IC[fit_mask]

    pars, covs = scipy.optimize.curve_fit(
        TripleGausConst,
        x_fit_data,
        y_fit_data,
        p0=(
            IC[IC_Pos_Idx],
            IC_Pos,
            0.1,
            0.0
        ),
        bounds=(
            [0, 0, 0, 0],
            [numpy.inf, numpy.inf,
             numpy.inf, numpy.inf]
        )
    )

    errs = numpy.sqrt(
        numpy.diag(covs)
    )

    # --------------------------------------------------
    # Plot
    # --------------------------------------------------

    if PLOT:

        fig, ax = plt.subplots(
            figsize=(8,4)
        )

        ax.step(
            xIC,
            IC,
            color='black',
            label='Summed IC spectrum'
        )

        ax.plot(
            x_fit_data,
            TripleGausConst(
                x_fit_data,
                *pars
            ),
            color='red',
            lw=2,
            label='Fit'
        )

        ax.legend()
        ax.grid(alpha=0.3)

        ax.set_xlabel(
            "Pulse height [V]"
        )

        ax.set_ylabel(
            "Counts"
        )

        plt.show()

    print(
        f"Peak = {pars[1]:.4f} ± {errs[1]:.4f} V"
    )

    return pars, errs, ScalingFactor