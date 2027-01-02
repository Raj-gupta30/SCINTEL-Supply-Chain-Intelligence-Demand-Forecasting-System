from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

PO_PATH = ROOT / "data" / "synthetic" / "purchase_orders.csv"
SUPPLIER_PATH = ROOT / "data" / "synthetic" / "suppliers.csv"

po = pd.read_csv(PO_PATH)
suppliers = pd.read_csv(SUPPLIER_PATH)

po["promised_date"] = pd.to_datetime(po["promised_date"])
po["actual_receipt_date"] = pd.to_datetime(po["actual_receipt_date"])

po["target_actual_late"] = (po["actual_receipt_date"] > po["promised_date"]).astype(int)

# compare the two lateness flag
print(pd.crosstab(
    po["supplier_late_flag"],
    po["target_actual_late"],
    rownames=["Supplier late flag"],
    colnames=["Actual delivery late"],
))

print("\nActual lateness rate:")
print(round(po["target_actual_late"].mean(), 4))

print("Supplier late event rate:")
print(round(po["supplier_late_flag"].mean(), 4))

# supplier level performance
summary = (
    po.groupby("supplier_id").agg(
        total_orders = ("po_id", "count"),
        actual_late_rate = ("target_actual_late", "mean"),
        supplier_late_rate=("supplier_late_flag", "mean"),
        average_actual_lead=("actual_lead_time_days", "mean")
    ).reset_index()
)

summary = summary.merge(
    suppliers,
    on= "supplier_id",
    how= "left"
)

print("\nSUPPLIER-LEVEL PERFORMANCE")
print(summary.sort_values("actual_late_rate", ascending=False,).to_string(index=False))

# correlation analysis
correlation_columns = [
    "reliability_score",
    "base_lead_time_days",
    "lead_time_std_days",
    "defect_rate",
    "actual_late_rate",
    "supplier_late_rate",
]

print("\nSUPPLIER-LEVEL CORRELATIONS")
print(summary[correlation_columns].corr().round(3))

# reliability group analysis
po_with_supplier = po.merge(
    suppliers[["supplier_id", "reliability_score", "base_lead_time_days"]],
    on= "supplier_id",
    how="left"
)

po_with_supplier["reliability_group"] = pd.cut(
    po_with_supplier["reliability_score"],
    bins = [0.0, 0.70, 0.80, 0.90, 1.0],
    labels=["Below 0.70", "0.70–0.80", "0.80–0.90", "0.90–1.00"],
    include_lowest=True
)

reliability_analysis = (
    po_with_supplier.groupby("reliability_group", observed=False)
    .agg(
        orders=("po_id", "count"),
        actual_late_rate=("target_actual_late", "mean"),
        supplier_late_rate=("supplier_late_flag", "mean"),
        avg_reliability=("reliability_score", "mean"),
    )
)

print("\nLATENESS BY RELIABILITY GROUP")
print(reliability_analysis.round(4))

print("\nDATA CHECKS")

print("Total purchase orders:", len(po))
print("Number of suppliers:", po["supplier_id"].nunique())

print("Actual late orders:", int(po["target_actual_late"].sum()),)

print("Supplier late events:", int(po["supplier_late_flag"].sum()),)

print("\nDIAGNOSTIC COMPLETED!")
