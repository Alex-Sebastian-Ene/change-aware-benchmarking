# Decision log

One entry per decision. Newest at the bottom.

| Date | Decision | Why | Who |
|------|----------|-----|-----|
|      |          |     |     |
| 2026-10-25 | Extend the fixed IRT protocol through gp-IRT, 1D Fisher, the D={1,2,3,5,8} random-selection sweep, and static/adaptive V-optimal MIRT. | Isolate estimator, selector and dimension changes; reuse existing gp-IRT, tune on validation, retain per-model paired results, and leave baseline defaults unchanged. Cost-awareness and fine-tuning analysis remain deferred. | A. Vijaykrishnan |
| 2026-10-26 | Separate frozen-model design from the fitting backend, expose parameter/callback adapters in stages 05–07, and add a fit-free visualisation notebook 08. | Teammates can reuse fitted IRT and ability estimators, attach V-optimal selection without refitting, and compare selection/estimation using the same records. | A. Vijaykrishnan |
| 2026-12-03 | Our headline is a paired change screen: from the parent's full answers and a small random sample of the child's, it gives the score change with 80% and 95% intervals and a dropped / tie / undecided verdict at a measured false-alarm rate, and IRT and the activation probe compete against it at equal numbers of items. | We rejected three other headlines. IRT efficiency and adaptive MBAT are already built but can at best draw level with published work (Fluid, ATLAS), MBAT gives no valid interval, and in Zhang et al.'s test on stronger models most prediction methods fell behind random sampling. The probe would be new evidence if it won, but `probe.py` is still a stub and the literature behind it is thin. The paired screen gives the best return by 11 Dec: its estimator and interval already exist, so `change.py` is about four days of thin layer, it is valid by construction for any model, we found no published method that combines these parts, and every outcome is reportable, including whether IRT or the probe beats it. | S. Ene |
