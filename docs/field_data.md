# Field data and forward modelling

The field magnetotelluric profile (16 stations, 100 frequencies, 5,338 retained data
points) is subject to the data provider's permission and is not redistributed.

## Reported field RMS

- Occam reference: 4.26 (assigned quality-control errors)
- Eight sampled candidates: 8.95-14.16
- Physics-based write-back: 4.52
- Uniform-initialized run: 4.32

## Mesh-depth check

Re-running the inversion with the same data and settings, but with the mesh extended
from 19.9 km to 337.4 km depth, lowers the reference RMS from 4.26 to 3.87 after 25
iterations without reaching the target of 1.0; the program reports that the minimum
possible misfit level may have been reached. Log:
`results/field/deep_mesh_trial_stage2.logfile`.

## Error-floor sensitivity

Recomputing the RMS under alternative error assignments changes the absolute values
while the candidate/reference ratio stays between 3.25 and 3.32. Numbers:
`results/field/error_floor_sensitivity.json`.
