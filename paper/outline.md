# Write-up outline (4 to 6 pages)

Every number traces to a CSV in `results/`. Results are reported per monkey.

1. **Summary.** The question, the headline claim, and its number.
2. **Background.** What fUS records; the alignment problem; what the 2023 study showed.
3. **Data and splits.** Sessions, roles, calibration and test trials. Note the
   departure from the original split and why.
4. **Methods.** Published decoder; masked autoencoder; two alignment options; classifier
   and calibration.
5. **Reproduction.** Paper numbers next to ours (`results/figures/reproduction_table.md`)
   and the per-session agreement with the logged closed-loop predictions
   (`results/figures/reproduction_agreement.md`). State plainly that the reuse baseline
   is the automatic part of the published alignment without its manual fallback, and
   that the first two monkey P sessions do not match the logged predictions.
6. **Results.**
   - RQ1 to RQ4, each marked passed, failed or inconclusive against its frozen pass mark.
   - Headline figure per monkey; all-conditions figure; ablations.
7. **Supporting analyses.** How early direction can be read; where the model looks.
8. **What did not work.** Negative results, failed ideas, sessions flagged by the
   alignment-quality score.
9. **Limits.** Two animals; one 2-D slice per session; small labelled data; held-out
   sessions per group.
