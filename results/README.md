# results

Small CSVs of final metrics, and the figures `make figures` builds from them.
Nothing here is derived from individual images. Empty until experiments are run
on the real data.

| File | Written by | One row per |
| --- | --- | --- |
| `calibration_<split>_<condition>[_<variant>].csv` | `fus_xsession.calibrate` | condition, session (or `pooled` over a group's sessions), seed, calibration size k |
| `tts_<split>_<condition>[_<variant>].csv` | `fus_xsession.calibrate` | condition, session, seed: trials to significance and zero-shot accuracy |
| `reproduction_sessions.csv`, `reproduction_table.csv` | `fus_xsession.baseline.reproduce` | session and mode; paper numbers next to this repository's |
| `onset.csv` | `fus_xsession.analysis.onset` | session and time point |
| `heldout_access.log` | any command that reads a held-out session | access |
| `figures/` | `make figures` | |

Columns shared by the calibration files: `accuracy` with `acc_ci_lo`/`acc_ci_hi`
(95% bootstrap over test trials), `mean_ang_err_deg` with its interval,
`p_binomial`, `p_perm`, `p_ang`, and `p_primary` (binomial for two targets,
angular-error null for eight). `reg_ncc_before`/`reg_ncc_after` score the
alignment; `reg_accepted` is false where it was rejected and no transform applied.
Every row carries the git commit and a hash of the config that produced it.
