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
mapping_records = []

for sku in products["sku_id"]:
    selected = rng.choice(
        suppliers["supplier_id"],
        size=int(rng.integers(1, 4)),
        replace=False
    )

    for supplier_id in selected:
        mapping_records.append({
            "sku_id": sku,
            "supplier_id": supplier_id,
            "min_order_qty": int(rng.choice([10, 20, 50, 100]))
        })

product_suppliers = pd.DataFrame(mapping_records)

print("Product-supplier relationships:",
      len(product_suppliers))

print("Products without suppliers:",
      products["sku_id"].isin(
          product_suppliers["sku_id"]
      ).eq(False).sum())


# PURCHASE ORDERS

n_orders = 1500

# Select valid product-supplier combinations
selected_pairs = product_suppliers.iloc[
    rng.integers(0, len(product_suppliers), n_orders)
].reset_index(drop=True)

selected_suppliers = suppliers.set_index("supplier_id").loc[selected_pairs["supplier_id"]].reset_index()

supplier_reliability = selected_suppliers["reliability_score"].to_numpy()

base_lead = selected_suppliers["base_lead_time_days"].to_numpy()

max_order_offset = (END_DATE - START_DATE).days - 25

order_dates = START_DATE + pd.to_timedelta(
    rng.integers(0, max_order_offset + 1, n_orders), unit="D"
)

late_probability = 1 - supplier_reliability

supplier_late = (rng.random(n_orders) < late_probability).astype(int)

extra_delay = np.where(
    supplier_late == 1,
    rng.integers(1, 8, n_orders),
    0
)

actual_lead = base_lead + extra_delay

ordered_qty = rng.integers(10, 500, n_orders)

received_qty = np.round(
    ordered_qty * rng.uniform(0.92, 1.0, n_orders)
).astype(int)

purchase_orders = pd.DataFrame({
    "po_id": [f"PO_{i:05d}" for i in range(n_orders)],
    "sku_id": selected_pairs["sku_id"],
    "supplier_id": selected_pairs["supplier_id"],
    "warehouse_id": rng.choice(warehouses["warehouse_id"], n_orders),
    "order_date": order_dates,
    "ordered_qty": ordered_qty,
    "promised_date": order_dates + pd.to_timedelta(base_lead, unit="D"),
    "actual_receipt_date": order_dates + pd.to_timedelta(actual_lead, unit="D"),
    "received_qty": received_qty
})

purchase_orders["supplier_late_flag"] = (purchase_orders["actual_receipt_date"] > purchase_orders["promised_date"]).astype(int)

purchase_orders["actual_lead_time"] = (purchase_orders["actual_receipt_date"] - purchase_orders["order_date"]).dt.days

# INBOUND SHIPMENTS
shipments = purchase_orders[["po_id", "supplier_id", "warehouse_id", "promised_date", "actual_receipt_date"]].copy()

shipments["shipment_id"] = [f"SHIP_{i:05d}" for i in range(n_orders)]

shipments["dispatch_date"] = (purchase_orders["order_date"]+ pd.Timedelta(days=1))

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
