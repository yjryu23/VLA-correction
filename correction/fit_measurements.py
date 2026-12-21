"""Fit measured calibration or local Jacobian CSV data, offline only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .calibration import fit_homography, calibration_rmse
from .jacobian import fit_jacobian


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibration", "jacobian"])
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation-csv", help="Independent calibration check points")
    args = parser.parse_args()
    with open(args.csv, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError("No measured rows in CSV")
    if args.mode == "calibration":
        keys = ["u_px", "v_px", "x_mm", "y_mm"]
        data = np.asarray([[float(row[k]) for k in keys] for row in rows])
        H = fit_homography(data[:, :2], data[:, 2:])
        result = {"H_pixel_to_mm": H.tolist(), "fit_rmse_mm": calibration_rmse(data[:, :2], data[:, 2:], H)}
        if args.validation_csv:
            with open(args.validation_csv, newline="", encoding="utf-8-sig") as file:
                independent = np.asarray([[float(row[k]) for k in keys] for row in csv.DictReader(file)])
            if not len(independent):
                raise ValueError("No validation rows")
            result["validation_rmse_mm"] = calibration_rmse(independent[:, :2], independent[:, 2:], H)
    else:
        if args.validation_csv:
            raise ValueError("--validation-csv currently supports calibration only")
        joints = [name for name in columns if name.startswith("delta_q_") and name.endswith("_deg")]
        if len(joints) < 2:
            raise ValueError("Need >=2 independently perturbed degree-based joint columns")
        dq = np.asarray([[float(row[k]) for k in joints] for row in rows])
        dx = np.asarray([[float(row[k]) for k in ["delta_x_mm", "delta_y_mm"]] for row in rows])
        J = fit_jacobian(dq, dx)
        residual = dq @ J.T - dx
        result = {"joint_columns": joints, "J_mm_per_deg": J.tolist(),
                  "fit_rmse_mm": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
                  "condition_number": float(np.linalg.cond(J))}
    result["approved_for_live_motion"] = False
    output = Path(args.output)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {output} (not approved for live motion)")


if __name__ == "__main__":
    main()
