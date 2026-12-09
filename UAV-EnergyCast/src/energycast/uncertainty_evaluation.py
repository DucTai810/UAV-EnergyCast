"""Physical-unit marginal scores and clearly identified flight coverage units."""
import numpy as np

from .adaptive_uncertainty import wilson_interval
from .probabilistic import flight_anchor_indices


def quantile_rows(truth,quantiles,flights,horizons,levels,quantity,metadata):
    rows=[]; q=np.asarray(levels)
    for j,h in enumerate(horizons):
        residual=truth[:,j,None]-quantiles[:,j]
        pinball=np.maximum(q*residual,(q-1)*residual)
        median_error=quantiles[:,j,2]-truth[:,j]
        row=dict(metadata,quantity=quantity,unit="W" if quantity=="power" else "Wh",horizon_s=h,
            n_windows=len(truth),n_flights=len(np.unique(flights)),pinball_mean=float(pinball.mean()),
            macro_flight_pinball=float(np.mean([pinball[flights==f].mean() for f in np.unique(flights)])),
            median_macro_mae=float(np.mean([np.abs(median_error[flights==f]).mean() for f in np.unique(flights)])),
            median_macro_rmse=float(np.mean([np.sqrt((median_error[flights==f]**2).mean()) for f in np.unique(flights)])))
        for k,level in enumerate(levels): row[f"pinball_q{int(round(100*level)):02d}"]=float(pinball[:,k].mean())
        rows.append(row)
    return rows


def interval_rows(truth,lower,upper,flights,origins,horizons,nominal,quantity,metadata,anchor_seed=731):
    if truth.shape!=lower.shape or truth.shape!=upper.shape or not np.isfinite([truth,lower,upper]).all() or (lower>upper).any():
        raise ValueError("Finite aligned interval arrays required")
    anchors=flight_anchor_indices(flights,origins,anchor_seed); rows=[]
    for j,h in enumerate(horizons):
        y,lo,hi=truth[:,j],lower[:,j],upper[:,j]; covered=(y>=lo)&(y<=hi)
        width=hi-lo; winkler=width+2/(1-nominal)*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
        flight_covered=np.asarray([covered[flights==f].all() for f in np.unique(flights)])
        anchor_picp=float(covered[anchors].mean()); whole_picp=float(flight_covered.mean())
        ci=wilson_interval(int(covered[anchors].sum()),len(anchors))
        unit=metadata.get("calibration_unit","one_anchor_per_flight")
        picp_target=whole_picp if unit=="flight_max" else anchor_picp
        rows.append(dict(metadata,quantity=quantity,unit="W" if quantity=="power" else "Wh",horizon_s=h,nominal_coverage=nominal,
            n_windows=len(y),n_flights=len(anchors),pointwise_picp=float(covered.mean()),anchor_picp=anchor_picp,
            anchor_ci95_low=ci[0],anchor_ci95_high=ci[1],flight_simultaneous_coverage=whole_picp,
            macro_flight_picp=float(np.mean([covered[flights==f].mean() for f in np.unique(flights)])),
            mpiw=float(width.mean()),interval_score=float(winkler.mean()),unit_calibration_error=abs(picp_target-nominal),
            pointwise_calibration_error=abs(float(covered.mean())-nominal),theoretical_coverage_guarantee_claimed=False))
    return rows
