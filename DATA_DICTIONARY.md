# File and array guide

All indices are zero-based. Time is in seconds, velocity in metres per second, range and altitude in metres. For each of the 28 development descents there are 120 output times. A step count cannot be interpreted as a common physical duration. The first and last output samples of the 28 tracks are 36.0–61.6 s apart.

## Revised analysis

- analysis/locked_L.npz, for L equal to 10, 20, 30, 40 or 50. The velocity array axes are descent, mask replicate, location, output time and velocity component. Location order is early, middle, late and distributed. Counts has axes descent, separation (2, 3, 6), and count type (available, retained).
- analysis/source_data/support_curves.npz. Difference is the change in vector-error norm for each gap relative to the distributed control. Axes are gap length, descent, position and time. Heights is the matrix of absolute reference altitudes. No hidden reference data are present.
- count_locked_tracks.csv gives raw and weighted errors by condition. The normalized column norm is multiplied by 1000. The same convention applies to count_locked_effects.csv and count_locked_differences.csv. The latter two report gap penalties and the difference between the late and early penalties. Positive means more error in the first named condition.
- weight_sweep.csv gives pointwise intervals from zero to unit altitude exponent. The values are velocities weighted with altitude expressed relative to 1 km. They retain units of m/s at every exponent.
- atlas.csv lists the event counts, duration, and pair coverage for the 32 examples used in Supplementary Figs. 1–28 and 34–37. The other five gap plates display the complete labelled set.

## Trajectory fitting and other controls

All tabular data mentioned below are in analysis/source_data unless otherwise noted. In trajectories.csv, comparisons.csv and time_series.csv the altitude-normalized values are per second without the factor of 1000.

- base is the fixed initializer, adjacent the first fit, pass1 the first rematch and full the final combined fit. single3, short and long use separations 3, 2 and 6. no_depth, no_slope, unshifted, isotropic and no_burn change one setting in the last fit. no_pixels removes the final visual objective. gated is the historical earlier candidate. thin and thin3 are the corresponding means over five raw thinning trials.
- matched.npz and thin0.npz to thin4.npz contain the velocity outputs of those experiments. thinning.csv lists the random seeds. The older position and support files document additional comparisons with separate budgets. They are not the inputs to the revised main figures.
- coverage.csv and the experiment results file sensitivity.csv cover the public input observations. Sensitivity is an output change divided by projected height. No hidden velocity error is obtained from it.
- projection.npz records the obliquely projected counts, spacecraft positions and range footprints of descent 07 for display. event_example.npz contains unwarped counts, motion-compensated images and the selected matches. The first five entries in each match are the source time index, source x and y, and destination x and y. The final entries are round-trip error and patch correlation.
- result/receipt.json is a point-in-time record for the postmortem ranking. The test JSON and output arrays are under project/experiment_archive/2026-12-12/exp18-dynamics-bundle/results/.
