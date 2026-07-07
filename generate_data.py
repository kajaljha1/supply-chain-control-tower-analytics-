"""
PROJECT: Supply Chain Control Tower & Order Fulfilment Analytics
STEP 1: Synthetic Data Generation

Generates 8 realistic tables for a fictional modular kitchen/furniture
manufacturer "KitchenCraft Interiors Pvt Ltd" with 4 plants, 15 suppliers,
200 customers, 50 products, and 50,000 order lines across 3 years.

Realistic problems are INTENTIONALLY injected so the dataset supports
meaningful KPI, EDA, and ML work:
 - Late orders (~22%) concentrated in specific plants/suppliers
 - Supplier delays correlated with specific suppliers (not random)
 - Stockouts on specific raw materials
 - Plant capacity-driven delays (Kolkata plant deliberately weaker)
 - Demand spikes before festival season (Oct-Nov)
 - Cancelled orders (~3%) and partial shipments (~8%)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = str(ROOT / "data") + "/"
(ROOT / "data").mkdir(exist_ok=True)

# ---------------------------------------------------------------
# DIM DATE (3 years)
# ---------------------------------------------------------------
start_date = datetime(2023, 1, 1)
end_date = datetime(2025, 12, 31)
dates = pd.date_range(start_date, end_date, freq="D")

dim_date = pd.DataFrame({"Date": dates})
dim_date["DateKey"] = dim_date["Date"].dt.strftime("%Y%m%d").astype(int)
dim_date["Year"] = dim_date["Date"].dt.year
dim_date["Quarter"] = dim_date["Date"].dt.quarter
dim_date["Month"] = dim_date["Date"].dt.month
dim_date["MonthName"] = dim_date["Date"].dt.strftime("%b")
dim_date["Week"] = dim_date["Date"].dt.isocalendar().week
dim_date["Day"] = dim_date["Date"].dt.day
dim_date["IsWeekend"] = dim_date["Date"].dt.dayofweek >= 5
# Festival season flag: Oct 1 - Nov 15 every year (Diwali season demand spike)
dim_date["FestivalSeasonFlag"] = dim_date["Date"].apply(
    lambda d: (d.month == 10) or (d.month == 11 and d.day <= 15)
)
dim_date = dim_date[["DateKey", "Date", "Year", "Quarter", "Month",
                      "MonthName", "Week", "Day", "IsWeekend", "FestivalSeasonFlag"]]

# ---------------------------------------------------------------
# DIM PLANT (4 plants - Kolkata deliberately weaker performer)
# ---------------------------------------------------------------
dim_plant = pd.DataFrame({
    "PlantID": ["PLANT-NORTH-01", "PLANT-WEST-01", "PLANT-SOUTH-01", "PLANT-EAST-01"],
    "PlantName": ["Gurgaon Plant", "Vadodara Plant", "Bengaluru Plant", "Kolkata Plant"],
    "Region": ["North", "West", "South", "East"],
    "CapacityUnitsPerDay": [220, 200, 210, 130],   # Kolkata has lowest capacity -> more delays
    "PlantType": ["Manufacturing", "Manufacturing", "Manufacturing", "Assembly"],
})
# Reliability factor used later to bias delay probability per plant
plant_delay_bias = {
    "PLANT-NORTH-01": 0.12,
    "PLANT-WEST-01": 0.15,
    "PLANT-SOUTH-01": 0.14,
    "PLANT-EAST-01": 0.34,   # Kolkata: chronic under-capacity -> high delay rate
}

# ---------------------------------------------------------------
# DIM SUPPLIER (15 suppliers, 3 deliberately unreliable)
# ---------------------------------------------------------------
supplier_names = [
    "Shree Plywood Industries", "National Laminates Co", "Ashirwad Hardware",
    "GreenBoard MDF Suppliers", "Precision Hinges Pvt Ltd", "Sunrise Timber Traders",
    "Metro Fittings & Fasteners", "EcoLam Surfaces", "Diamond Plyboard Ltd",
    "Superior Handles Mfg", "Coastal Wood Imports", "United Laminate Works",
    "Apex Hardware Solutions", "Regal Plywood Co", "Trident Fittings Ltd",
]
materials = ["Plywood", "Laminate", "Hardware", "MDF", "Hinges"]

dim_supplier = pd.DataFrame({
    "SupplierID": [f"SUP-{i+1:03d}" for i in range(15)],
    "SupplierName": supplier_names,
    "MaterialSupplied": np.random.choice(materials, 15),
    "Region": np.random.choice(["North", "South", "East", "West"], 15),
    "StandardLeadTimeDays": np.random.choice([7, 10, 12, 15], 15),
})
# 3 suppliers deliberately unreliable (used to bias procurement delays)
unreliable_suppliers = ["SUP-003", "SUP-008", "SUP-013"]

# ---------------------------------------------------------------
# DIM CUSTOMER (200 customers)
# ---------------------------------------------------------------
regions = ["North", "South", "East", "West"]
cities_by_region = {
    "North": ["Delhi", "Gurgaon", "Chandigarh", "Lucknow"],
    "South": ["Bengaluru", "Chennai", "Hyderabad", "Coimbatore"],
    "East": ["Kolkata", "Bhubaneswar", "Patna", "Guwahati"],
    "West": ["Mumbai", "Pune", "Ahmedabad", "Surat"],
}
cust_regions = np.random.choice(regions, 200)
dim_customer = pd.DataFrame({
    "CustomerID": [f"CUST-{i+1:04d}" for i in range(200)],
    "CustomerName": [f"Customer_{i+1:04d}" for i in range(200)],
    "CustomerType": np.random.choice(["B2C", "B2B", "Dealer"], 200, p=[0.5, 0.2, 0.3]),
    "Region": cust_regions,
    "City": [np.random.choice(cities_by_region[r]) for r in cust_regions],
    "SalesChannel": np.random.choice(["Direct", "Dealer", "Online"], 200, p=[0.35, 0.35, 0.30]),
})

# ---------------------------------------------------------------
# DIM PRODUCT (50 products)
# ---------------------------------------------------------------
categories = ["Modular Kitchen", "Wardrobe", "Furniture"]
product_rows = []
for i in range(50):
    cat = np.random.choice(categories, p=[0.5, 0.3, 0.2])
    material = np.random.choice(["Plywood", "MDF", "Laminate"])
    product_rows.append({
        "ProductID": f"PROD-{i+1:03d}",
        "ProductName": f"{cat} Unit {i+1}",
        "Category": cat,
        "UnitPrice": np.random.randint(8000, 65000),
        "StandardLeadTimeDays": np.random.choice([10, 14, 18, 21]),
        "MaterialType": material,
    })
dim_product = pd.DataFrame(product_rows)

# ---------------------------------------------------------------
# FACT PROCUREMENT (Purchase Orders - ~5,000 rows)
# ---------------------------------------------------------------
n_po = 5000
po_supplier = np.random.choice(dim_supplier["SupplierID"], n_po)
po_plant = np.random.choice(dim_plant["PlantID"], n_po)
po_dates = np.random.choice(dim_date[dim_date["Year"] >= 2023]["Date"], n_po)

proc_rows = []
for i in range(n_po):
    sup = po_supplier[i]
    std_lead = dim_supplier.loc[dim_supplier["SupplierID"] == sup, "StandardLeadTimeDays"].values[0]
    po_date = pd.Timestamp(po_dates[i])
    expected_delivery = po_date + timedelta(days=int(std_lead))

    # unreliable suppliers have much higher chance & magnitude of delay
    if sup in unreliable_suppliers:
        is_late = np.random.random() < 0.55
        delay_days = np.random.randint(4, 15) if is_late else np.random.randint(-1, 2)
    else:
        is_late = np.random.random() < 0.15
        delay_days = np.random.randint(1, 6) if is_late else np.random.randint(-1, 2)

    actual_delivery = expected_delivery + timedelta(days=int(delay_days))
    ordered_qty = np.random.randint(100, 2000)
    received_qty = ordered_qty if np.random.random() > 0.05 else int(ordered_qty * np.random.uniform(0.6, 0.95))

    proc_rows.append({
        "PurchaseOrderID": f"PO-{i+1:06d}",
        "SupplierID": sup,
        "PlantID": po_plant[i],
        "MaterialID": np.random.choice(dim_product["ProductID"]),  # simplified: reuse product ids for raw material ref
        "PODate": po_date,
        "ExpectedDeliveryDate": expected_delivery,
        "ActualDeliveryDate": actual_delivery,
        "OrderedQty": ordered_qty,
        "ReceivedQty": received_qty,
        "IsLateDelivery": actual_delivery > expected_delivery,
    })
fact_procurement = pd.DataFrame(proc_rows)

# ---------------------------------------------------------------
# FACT ORDERS (50,000 order lines across 3 years)
# ---------------------------------------------------------------
n_orders = 50000
order_dates_pool = dim_date[(dim_date["Year"] >= 2023)].copy()
# Weight festival-season dates higher to create a real, visible demand spike
order_dates_pool["Weight"] = np.where(order_dates_pool["FestivalSeasonFlag"], 2.5, 1.0)
order_dates_pool["Weight"] = order_dates_pool["Weight"] / order_dates_pool["Weight"].sum()

order_rows = []
sampled_date_rows = order_dates_pool.sample(
    n=n_orders, weights="Weight", replace=True
).reset_index(drop=True)

for i in range(n_orders):
    order_date_row = sampled_date_rows.iloc[i]
    order_date = order_date_row["Date"]
    is_festival = order_date_row["FestivalSeasonFlag"]

    customer = dim_customer.sample(1).iloc[0]
    product = dim_product.sample(1).iloc[0]
    plant = np.random.choice(dim_plant["PlantID"])

    std_lead = product["StandardLeadTimeDays"]
    # Buffer sized to cover typical production_start lag (~1.5d) + dispatch lag (~2d)
    # + transit (~5d) = ~8.5d baseline, plus ~3.5d slack, so an ON-TIME production
    # run results in an ON-TIME delivery. Only injected delays should cause lateness.
    requested_delivery = order_date + timedelta(days=int(std_lead) + 12)

    base_delay_prob = plant_delay_bias[plant]
    if is_festival:
        base_delay_prob += 0.08  # extra strain during festival demand spike

    is_cancelled = np.random.random() < 0.03
    if is_cancelled:
        order_status = "Cancelled"
        production_start = pd.NaT
        production_complete = pd.NaT
        dispatch_date = pd.NaT
        actual_delivery = pd.NaT
        is_late = False
        delay_reason = "None"
        is_partial = False
    else:
        production_start = order_date + timedelta(days=np.random.randint(1, 3))
        delay_triggered = np.random.random() < base_delay_prob
        prod_duration = std_lead + (np.random.randint(3, 10) if delay_triggered else np.random.randint(-1, 2))
        production_complete = production_start + timedelta(days=max(int(prod_duration), 1))
        dispatch_date = production_complete + timedelta(days=np.random.randint(1, 3))
        transit_days = np.random.randint(2, 8)
        actual_delivery = dispatch_date + timedelta(days=transit_days)

        is_late = actual_delivery > requested_delivery
        is_partial = np.random.random() < 0.08

        if is_late:
            delay_reason = np.random.choice(
                ["Plant Capacity", "Supplier Material Shortage", "Logistics Delay"],
                p=[0.45, 0.35, 0.20]
            )
        else:
            delay_reason = "None"

        order_status = np.random.choice(
            ["Delivered", "Dispatched", "In Production"], p=[0.80, 0.12, 0.08]
        )
        if order_status != "Delivered":
            actual_delivery = pd.NaT
            is_late = False if order_status != "Dispatched" else is_late

    order_qty = np.random.randint(1, 6)
    order_value = order_qty * product["UnitPrice"]

    order_rows.append({
        "OrderLineID": f"OL-{i+1:07d}",
        "OrderID": f"ORD-{(i//1)+1:07d}",  # simplified: mostly 1 line per order for this project
        "QuotationID": f"SQ-{i+1:07d}",
        "CustomerID": customer["CustomerID"],
        "ProductID": product["ProductID"],
        "PlantID": plant,
        "OrderDate": order_date,
        "RequestedDeliveryDate": requested_delivery,
        "ProductionStartDate": production_start,
        "ProductionCompleteDate": production_complete,
        "DispatchDate": dispatch_date,
        "ActualDeliveryDate": actual_delivery,
        "OrderQty": order_qty,
        "OrderValue": order_value,
        "OrderStatus": order_status,
        "DelayReasonCode": delay_reason,
        "IsLate": is_late,
        "IsPartialShipment": is_partial,
        "IsFestivalOrder": is_festival,
    })

fact_orders = pd.DataFrame(order_rows)

# ---------------------------------------------------------------
# FACT INVENTORY (daily snapshot, last 180 days, 4 plants x 50 products)
# ---------------------------------------------------------------
inv_dates = dim_date[dim_date["Date"] >= (end_date - timedelta(days=180))]["Date"].tolist()
inv_rows = []
stockout_prone_products = dim_product.sample(8)["ProductID"].tolist()  # 8 SKUs deliberately stockout-prone

for plant in dim_plant["PlantID"]:
    for _, prod in dim_product.iterrows():
        reorder_point = np.random.randint(50, 150)
        stock = np.random.randint(reorder_point, reorder_point * 2)
        prone = prod["ProductID"] in stockout_prone_products
        for d in inv_dates:
            demand = np.random.randint(8, 20)
            if prone:
                # Under-replenished on purpose -> frequent, visible stockouts
                replenish = max(demand + np.random.randint(-15, 5), 0)
            else:
                # Well-managed items: replenishment roughly tracks demand
                replenish = max(demand + np.random.randint(-3, 10), 0)
            stock = max(stock - demand + replenish, 0)
            stockout_flag = stock == 0
            inv_rows.append({
                "InventorySnapshotID": f"INV-{plant}-{prod['ProductID']}-{d.strftime('%Y%m%d')}",
                "DateKey": int(d.strftime("%Y%m%d")),
                "PlantID": plant,
                "ProductID": prod["ProductID"],
                "OpeningStock": stock + demand,
                "ClosingStock": stock,
                "ReorderPoint": reorder_point,
                "StockoutFlag": stockout_flag,
            })
fact_inventory = pd.DataFrame(inv_rows)

# ---------------------------------------------------------------
# SAVE ALL TABLES
# ---------------------------------------------------------------
dim_date.to_csv(OUT + "dim_date.csv", index=False)
dim_plant.to_csv(OUT + "dim_plant.csv", index=False)
dim_supplier.to_csv(OUT + "dim_supplier.csv", index=False)
dim_customer.to_csv(OUT + "dim_customer.csv", index=False)
dim_product.to_csv(OUT + "dim_product.csv", index=False)
fact_orders.to_csv(OUT + "fact_orders.csv", index=False)
fact_inventory.to_csv(OUT + "fact_inventory.csv", index=False)
fact_procurement.to_csv(OUT + "fact_procurement.csv", index=False)

print("Data generation complete.")
print(f"fact_orders: {len(fact_orders):,} rows")
print(f"fact_inventory: {len(fact_inventory):,} rows")
print(f"fact_procurement: {len(fact_procurement):,} rows")
print(f"dim_customer: {len(dim_customer):,} rows")
print(f"dim_product: {len(dim_product):,} rows")
print(f"dim_plant: {len(dim_plant):,} rows")
print(f"dim_supplier: {len(dim_supplier):,} rows")
print(f"dim_date: {len(dim_date):,} rows")
