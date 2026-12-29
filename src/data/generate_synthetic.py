from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

OUTPUT = Path("data/synthetic")
OUTPUT.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2025-01-01")
END_DATE = pd.Timestamp("2025-06-30")

# SUPPLIERS

n_suppliers = 20

suppliers = pd.DataFrame({
    "supplier_id": [f"SUP_{i:03d}" for i in range(n_suppliers)],
    "reliability_score": rng.uniform(0.65, 0.99, n_suppliers).round(3),
    "base_lead_time_days": rng.integers(2, 15, n_suppliers),
    "lead_time_std_days": rng.uniform(1, 4, n_suppliers).round(2),
    "defect_rate": rng.uniform(0.001, 0.08, n_suppliers).round(3),
    "region": rng.choice(["North", "South", "East", "West"], n_suppliers)
})

# PRODUCTS

n_products = 200

products = pd.DataFrame({
    "sku_id": [f"SKU_{i:04d}" for i in range(n_products)],
    "category": rng.choice(["Electronics", "Fashion", "Home", "Beauty", "Grocery"], n_products),
    "unit_cost": rng.uniform(50, 5000, n_products).round(2),
    "criticality": rng.choice(["Low", "Medium", "High"], n_products, p=[0.3, 0.45, 0.25])
})

# WAREHOUSES

warehouses = pd.DataFrame({
    "warehouse_id": [f"WH_{i:02d}" for i in range(1, 6)],
    "region": ["North", "South", "East", "West", "Central"],
    "capacity": [50000, 40000, 35000, 45000, 30000]
})

# PRODUCT-SUPPLIER MAPPING

product_suppliers = pd.DataFrame({
    "sku_id": rng.choice(products["sku_id"], 400),
    "supplier_id": rng.choice(suppliers["supplier_id"], 400),
    "min_order_qty": rng.choice([10, 20, 50, 100], 400)
}).drop_duplicates(["sku_id", "supplier_id"])

# PURCHASE ORDERS

n_orders = 1500

supplier_idx = rng.integers(0, n_suppliers, n_orders)
order_dates = START_DATE + pd.to_timedelta(
    rng.integers(0, (END_DATE - START_DATE).days - 15, n_orders),
    unit="D"
)

selected_suppliers = suppliers.iloc[supplier_idx].reset_index(drop=True)

base_lead = selected_suppliers["base_lead_time_days"].to_numpy()
lead_std = selected_suppliers["lead_time_std_days"].to_numpy()
reliability = selected_suppliers["reliability_score"].to_numpy()

delay_days = np.maximum(0,
    np.round(rng.normal(
        loc=(1 - reliability) * 12,
        scale=lead_std
    )).astype(int)
)

actual_lead = base_lead + delay_days

purchase_orders = pd.DataFrame({
    "po_id": [f"PO_{i:05d}" for i in range(n_orders)],
    "sku_id": rng.choice(products["sku_id"], n_orders),
    "supplier_id": selected_suppliers["supplier_id"],
    "warehouse_id": rng.choice(warehouses["warehouse_id"], n_orders),
    "order_date": order_dates,
    "ordered_qty": rng.integers(10, 500, n_orders),
    "promised_date": order_dates + pd.to_timedelta(base_lead, unit="D"),
    "actual_receipt_date": order_dates + pd.to_timedelta(
        actual_lead, unit="D"
    ),
    "received_qty": np.round(
        rng.uniform(0.92, 1.0, n_orders)
        * rng.integers(10, 500, n_orders)
    ).astype(int)
})

# Correct received quantity
purchase_orders["received_qty"] = (
    purchase_orders["ordered_qty"]
    * rng.uniform(0.92, 1.0, n_orders)
).round().astype(int)

purchase_orders["supplier_late_flag"] = (
    purchase_orders["actual_receipt_date"]
    > purchase_orders["promised_date"]
).astype(int)

purchase_orders["actual_lead_time"] = (
    purchase_orders["actual_receipt_date"]
    - purchase_orders["order_date"]
).dt.days

# INBOUND SHIPMENTS

shipments = purchase_orders[["po_id", "supplier_id", "warehouse_id","promised_date", "actual_receipt_date"]].copy()

shipments["shipment_id"] = [f"SHIP_{i:05d}" for i in range(len(shipments))]

shipments["dispatch_date"] = (purchase_orders["order_date"].values + pd.to_timedelta(base_lead * 0, unit="D"))

shipments["is_late"] = (shipments["actual_receipt_date"] > shipments["promised_date"]).astype(int)

# INVENTORY SNAPSHOTS

inventory = pd.MultiIndex.from_product(
    [
        products["sku_id"],
        warehouses["warehouse_id"],
        pd.date_range(START_DATE, END_DATE, freq="D")
    ],
    names=["sku_id", "warehouse_id", "snapshot_date"]
).to_frame(index=False)

inventory["on_hand_qty"] = rng.integers(0, 600, len(inventory))

inventory["reorder_point"] = rng.integers(50, 150, len(inventory))

inventory["stockout_flag"] = (inventory["on_hand_qty"] == 0).astype(int)


tables = {
    "suppliers": suppliers,
    "products": products,
    "warehouses": warehouses,
    "product_suppliers": product_suppliers,
    "purchase_orders": purchase_orders,
    "shipments": shipments,
    "inventory_daily": inventory
}

for name, df in tables.items():
    df.to_csv(OUTPUT / f"{name}.csv", index=False)
    print(f"{name}: {df.shape}")

print("\nSynthetic data generation completed!")
