# SafeProcess 2027 preparation

Checked 12 December 2026 against the [2027 benchmark hub](https://vehsys.gitlab-pages.liu.se/dx_safeprocess_benchmarks/) and [LiU-ICE page](https://vehsys.gitlab-pages.liu.se/dx_safeprocess_benchmarks/liuice/).

The hub gives 29 April 2027 as the submission date and requests an interest email to Daniel Jung (daniel.jung@liu.se). It calls for Python/Docker, while the LiU-ICE subpage also mentions Matlab and an older runner. Obtain the actual current harness before implementing task 7.2.

The documented class has `Initialization()` and `Input(sample)`. Outputs are a detection flag and five non-negative isolation weights ordered f_pic, f_pim, f_waf, f_iml, f_x. Weights sum to zero without detection and one with detection. Native metrics are FAR, TDR and FIA; published score is ((1−FAR)+TDR+FIA)/3. Use only provided training data.

The repo's closed-set gates do not supply unknown-fault recognition. No wrapper, Docker validation, registration or submission is claimed complete.

## Ready-to-send interest note

To: Daniel Jung <daniel.jung@liu.se>  
Subject: Interest in SafeProcess 2027 LiU-ICE benchmark — MICoRe-FUSE, VIT Vellore

Dear Dr Jung,

We are Badampudi Agasthya Anirudh and Akshat Agrawal from VIT Vellore, working on MICoRe-FUSE. We would like to register our interest in the LiU-ICE benchmark.

Could you confirm the current Python/Docker evaluation package, sample schema, reset behavior, dependency policy for NumPy/SciPy/scikit-learn, documentation length and submission deadline/time zone?

Best regards,  
Badampudi Agasthya Anirudh and Akshat Agrawal

Status: draft only; not sent. Team sender/contact and organiser reply remain outstanding.

## 20 December contract implementation
`diagnosis_system.py` contains a strict, provisional Initialization/Input adapter
for a reviewed JSON linear-model bundle. It rejects missing models and mismatched
schemas, returns five ordered isolation probabilities, and leaves detection false
with all zeros below the fixed detection threshold. It is not the official harness
or a trained LiU-ICE system. `Dockerfile` verifies import/model initialization when
a reviewed bundle is mounted; no Docker engine was available in the local runner.
