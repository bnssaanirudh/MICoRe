"""Structural fault-isolability analysis for sensor subsets."""
import numpy as np
import faultdiagnosistoolbox as fdt


def restrict_sensors(model, keep):
    """Copy of an FDT model in which only the sensors in `keep` are measured.

    Each sensor appears in exactly one measurement equation; for a dropped
    sensor that equation is removed, so its physical variable becomes unknown.
    """
    unknown = sorted(set(keep) - set(model.z))
    if unknown:
        raise ValueError(f"not sensors of the model: {unknown}")
    drop_cols = [k for k, z in enumerate(model.z) if z not in keep]
    drop_rows = []
    for k in drop_cols:
        rows = np.flatnonzero(model.Z[:, k])
        if len(rows) != 1:
            raise ValueError(f"sensor {model.z[k]} appears in {len(rows)} equations, expected 1")
        drop_rows.append(rows[0])
    rows = [r for r in range(model.ne()) if r not in drop_rows]
    cols = [k for k in range(len(model.z)) if k not in drop_cols]
    return fdt.DiagnosisModel(
        {
            "type": "MatrixStruc",
            "X": model.X[rows],
            "F": model.F[rows],
            "Z": model.Z[np.ix_(rows, cols)],
            "x": list(model.x),
            "f": list(model.f),
            "z": [model.z[k] for k in cols],
        },
        name=f"{model.name} | {','.join(sorted(keep))}",
    )


def isolability_matrix(model, keep):
    """FDT matrix im with im[i, j] = 1 when fault i cannot be isolated from fault j."""
    return np.asarray(restrict_sensors(model, keep).IsolabilityAnalysis(), dtype=int)


def isolable_pairs(model, keep):
    """Unordered fault pairs (i, j), i < j, that are structurally isolable in both
    directions when only `keep` is measured."""
    im = isolability_matrix(model, keep)
    f = list(model.f)
    return sorted(
        (f[i], f[j]) for i in range(len(f)) for j in range(i + 1, len(f)) if im[i, j] == 0 and im[j, i] == 0
    )
