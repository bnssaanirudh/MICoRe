# Proposed TARP course integration

MICoRe-FUSE is the research-focused project selected in the prior project comparison for TARP/TAARP. The robotics project was preferred separately for AR/VR. No expansion of the course acronym is inferred here.

## Bounded course project

Build a reproducible mechanism-localization study around the recovered V4 synthetic pipeline. The course deliverable should explain the problem, a causal graph, the sensor sources, residual construction, matched baselines, evaluation, and failure cases. Retain the physical pilot as an honest transfer study; it currently underperforms a simpler baseline.

| Deliverable | Concrete content |
|---|---|
| Problem and literature review | Changed-mechanism localization; relation to causal representation, residual diagnosis, multiview fusion and calibration |
| Method implementation | Graph-guided residuals, full/diagonal scoring, sparse or learned localization, strong source-only and feature-fusion comparators |
| Controlled experiment | Locked synthetic worlds, paired method comparisons, graph/noise/missingness stress, repeatable table generation |
| Physical analysis | Inspect the recovered Causal Chambers pilot; report its endpoint, temporal split, and negative comparator result |
| Demo | Select a graph and intervention; show source observations, residual scores, ranked mechanisms, downstream effects, and uncertainty |
| Final report | Research questions, assumptions, implementation, results, error analysis, limitations, and reproducibility instructions |

## Suggested presentation script

“A change in one part of a system can create abnormal readings elsewhere. Our project asks whether measurements from more than one source help identify where the change began. We model expected behavior using a candidate causal graph, compute residuals, and compare several ways of combining them. The latest synthetic study is promising, but a physical pilot performs worse than early-fusion logistic regression. Our course objective is to reproduce the evidence, isolate which component helps, and explain when the method fails.”

## Optional AR/VR direction

An AR overlay could place ranked mechanism alerts and source availability on a simulated instrument or equipment diagram. This would be a proposed visualization layer; it would not establish the scientific localization claim. Evaluate the interface separately for correctness, latency, comprehension, and uncertainty display. It is not a recovered implemented AR/VR result.

## Suggested milestone sequence

1. Audit the existing corpus and freeze a small course experiment.
2. Reproduce primary metrics and matched baselines.
3. Run one focused graph or source-loss study.
4. Analyze the physical pilot and failure modes.
5. Build the demo and prepare the research report.

Do not describe a new physical campaign, external baseline, AR overlay, or theoretical result as completed until its implementation and evidence have been added.
