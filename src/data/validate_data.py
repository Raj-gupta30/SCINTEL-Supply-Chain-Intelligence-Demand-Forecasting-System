
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/synthetic")

# LOAD TABLES
tables = {
    name: pd.read_csv(DATA_PATH / f"{name}.csv")
    for name in [
        "suppliers",
        "products",
        "warehouses",
        "product_suppliers",
        "purchase_orders",
        "shipments",
        "inventory_daily",
        "sales_daily"
    ]
}

suppliers = tables["suppliers"]
products = tables["products"]
warehouses = tables["warehouses"]
product_suppliers = tables["product_suppliers"]
purchase_orders = tables["purchase_orders"]
shipments = tables["shipments"]
inventory = tables["inventory_daily"]
sales_daily = tables["sales_daily"]

# UNIQUE KEY VALIDATION
primary_keys = {
    "suppliers": ("supplier_id", suppliers),
    "products": ("sku_id", products),
    "warehouses": ("warehouse_id", warehouses),
    "purchase_orders": ("po_id", purchase_orders),
    "shipments": ("shipment_id", shipments)
}

for name, (key, df) in primary_keys.items():
    duplicates = df[key].duplicated().sum()
    print(f"{name} duplicate IDs: {duplicates}")
    assert duplicates == 0, f"Duplicate key in {name}"

# Composite keys
assert not product_suppliers.duplicated(["sku_id", "supplier_id"]).any()

assert not inventory.duplicated(["sku_id", "warehouse_id", "snapshot_date"]).any()

# FOREIGN KEY VALIDATION
def check_fk(child, child_col, parent, parent_col):
    invalid = ~child[child_col].isin(parent[parent_col])
    count = invalid.sum()

    print(f"{child_col} invalid references: {count}")

    assert count == 0, f"Invalid FK: {child_col}"


check_fk(purchase_orders, "sku_id", products, "sku_id")
check_fk(purchase_orders, "supplier_id", suppliers, "supplier_id")
check_fk(purchase_orders, "warehouse_id", warehouses, "warehouse_id")

check_fk(shipments, "po_id", purchase_orders, "po_id")

check_fk(inventory, "sku_id", products, "sku_id")
check_fk(inventory, "warehouse_id", warehouses, "warehouse_id")

check_fk(product_suppliers, "sku_id", products, "sku_id")
check_fk(product_suppliers, "supplier_id", suppliers, "supplier_id")

check_fk(sales_daily, "sku_id", products, "sku_id")
check_fk(sales_daily, "warehouse_id", warehouses, "warehouse_id")

# Product-supplier business relationship validation
po_mapping = purchase_orders[
    ["sku_id", "supplier_id"]
].drop_duplicates()

approved_mapping = product_suppliers[
    ["sku_id", "supplier_id"]
].drop_duplicates()

check = po_mapping.merge(
    approved_mapping,
    on=["sku_id", "supplier_id"],
    how="left",
    indicator=True
)

invalid_pairs = (check["_merge"] == "left_only").sum()

print("Unapproved product-supplier pairs:", invalid_pairs)

assert invalid_pairs == 0

# DATE VALIDATION
date_columns = {
    "purchase_orders": ["order_date", "promised_date", "actual_receipt_date"],
    "shipments": ["promised_date", "actual_receipt_date", "dispatch_date"]
}

for table_name, columns in date_columns.items():
    for column in columns:
        tables[table_name][column] = pd.to_datetime(tables[table_name][column])

assert (purchase_orders["promised_date"] >= purchase_orders["order_date"]).all()

assert (purchase_orders["actual_receipt_date"] >= purchase_orders["order_date"]).all()

assert (shipments["dispatch_date"] <= shipments["actual_receipt_date"]).all()

# BUSINESS LOGIC VALIDATION

assert (purchase_orders["ordered_qty"] > 0).all()

assert (purchase_orders["received_qty"] >= 0).all()

assert (purchase_orders["received_qty"] <= purchase_orders["ordered_qty"]).all()

assert purchase_orders["supplier_late_flag"].isin([0, 1]).all()

assert inventory["stockout_flag"].isin([0, 1]).all()

# Verify target consistency
expected_late = (purchase_orders["actual_receipt_date"] > purchase_orders["promised_date"]).astype(int)

assert (purchase_orders["supplier_late_flag"] == expected_late).all()

# MISSING VALUE AUDIT
print("\nMISSING VALUE AUDIT")

for name, df in tables.items():
    missing = df.isnull().sum().sum()
    print(f"{name}: {missing} missing values")

# TARGET DISTRIBUTION
print("\nSUPPLIER LATE DISTRIBUTION")

print(purchase_orders["supplier_late_flag"].value_counts(normalize=True).round(3))

print("\nSTOCKOUT DISTRIBUTION")

print(inventory["stockout_flag"].value_counts(normalize=True).round(3))

# INVENTORY FLOW VALIDATION
# No negative inventory
assert (inventory["on_hand_qty"] >= 0).all()

assert (inventory["opening_qty"] >= 0).all()
assert (inventory["inbound_qty"] >= 0).all()

# Inventory balance equation
expected_closing = (inventory["opening_qty"] + inventory["inbound_qty"] - inventory["fulfilled_qty"])

assert (
    inventory["on_hand_qty"] == expected_closing
).all()

# Demand fulfillment equation
expected_demand = (
    inventory["fulfilled_qty"]
    + inventory["lost_sales_qty"]
)

assert (
    inventory["demand_qty"] == expected_demand
).all()

# Stockout must mean unmet demand
expected_stockout = (
    inventory["lost_sales_qty"] > 0
).astype(int)

assert (
    inventory["stockout_flag"] == expected_stockout
).all()

# Sales and inventory consistency
assert (
    sales_daily["demand_qty"].equals(
        inventory["demand_qty"]
    )
)

assert (
    sales_daily["fulfilled_qty"].equals(
        inventory["fulfilled_qty"]
    )
)

assert (
    sales_daily["lost_sales_qty"].equals(
        inventory["lost_sales_qty"]
    )
)

print("\nINVENTORY FLOW VALIDATION PASSED!")

print(
    "Total demand:",
    inventory["demand_qty"].sum()
)

print(
    "Total fulfilled:",
    inventory["fulfilled_qty"].sum()
)

print(
    "Total lost sales:",
    inventory["lost_sales_qty"].sum()
)

print(
    "Stockout event rate:",
    round(inventory["stockout_flag"].mean() * 100, 2),
    "%"
)


print("\nALL DATA VALIDATION CHECKS PASSED!")