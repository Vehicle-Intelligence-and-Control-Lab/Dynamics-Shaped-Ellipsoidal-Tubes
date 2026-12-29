# Terms of use

Copyright (c) 2026 Bongsob Song. All rights reserved.

This code accompanies a manuscript under review. It is provided so that the reviewers and editors
can read it and run it to verify the results of the manuscript. No other use is permitted, and no
open-source licence is granted. In particular, the code may not be redistributed, modified for
other purposes, or used in other work without the written permission of the author.

The terms above do not apply to the following material, which carries its own terms.

- **Wind records** (`data/wind/*.csv`): weather data by [Open-Meteo.com](https://open-meteo.com/),
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The attribution and the
  changes made are stated in `data/wind/README.md`.
- **Conformal ellipsoid**: the function `conformal_radius` in `tubes/utils/calibration.py` follows the
  rule of the code released with the comparison method,
  [conformal-prediction-smpc](https://gitlab.ethz.ch/ics/conformal-prediction-smpc)
  (commit `59cbe2f4`), Copyright (c) 2025 Lukas Vogel, Andrea Carron, Elefterhios Vlahakis, and
  Dimos V. Dimarogonas, MIT License. That code is not included here.
