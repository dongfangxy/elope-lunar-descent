# Licensing and provenance

The original software and its documentation are distributed under the [MIT License](LICENSE), copyright 2026 ELOPE contributors. The source dataset and its derivatives have separate terms.

## Data

Ondřej Dvořák, Marcus Märtens and Dario Izzo, *Event-based Lunar OPtical flow Egomotion estimation (ELOPE) dataset*, version 1 (2025), [Zenodo, doi:10.5281/zenodo.15421707](https://doi.org/10.5281/zenodo.15421707). The original release is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The original 93 NPZ files are available from the authors at that DOI.

The numeric arrays, event projections, derived images, velocity estimates and summaries derived from that dataset in this repository are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This covers the numerical content of analysis/*.npz, analysis/source_data/, the experiment results in project/, project/outputs/ and the data-based overview in docs/. Changes include temporal aggregation, projection, matching, trajectory estimation, subsampling and statistical summaries. Credit the original creators and ELOPE contributors, identify any changes and include the licence link when reusing these data.

## Research and software

The [leaderboard screenshot](docs/elope-postmortem-leaderboard-2026-12-12.png) shows the [ESA Kelvins ELOPE postmortem leaderboard](https://kelvins.esa.int/elope/leaderboard/postmortem-leaderboard) on 12 December 2026. The website design, artwork and third-party marks remain the property of their respective owners and are excluded from the project licences.

The competition is described by Fanti et al., [Event-based lunar optical flow egomotion estimation challenge: design and results of the ELOPE competition](https://doi.org/10.1038/s44453-026-00033-0), npj Space Exploration 2, 18 (2026). The dated numerical comparison in result/receipt.json is a factual extract from the [ESA Kelvins postmortem leaderboard](https://kelvins.esa.int/elope/leaderboard/postmortem-leaderboard), separate from the original competition.

The context illustration in art/ was rendered with Blender using original procedural geometry. Its source files and the resulting illustration are included under the project MIT licence. It does not depict the actual benchmark terrain. No publisher figures, third-party design guides, manuscript PDFs, external video, browser profiles or account files are distributed. Python packages and Blender retain their own licences and are not bundled. OpenAI Codex assisted with software development, experiments and documentation. The project is independent of ESA, the dataset authors and the publisher.
