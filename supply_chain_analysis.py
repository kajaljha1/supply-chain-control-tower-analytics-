
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
CHARTS = OUTPUT / "charts"
OUTPUT.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)

def as_bool(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    ).fillna(False)

def load_data():
    orders = pd.read_csv(DATA / "fact_orders.csv")
    plants = pd.read_csv(DATA / "dim_plant.csv")
    products = pd.read_csv(DATA / "dim_product.csv")
    customers = pd.read_csv(DATA / "dim_customer.csv")
    suppliers = pd.read_csv(DATA / "dim_supplier.csv")
    inventory = pd.read_csv(DATA / "fact_inventory.csv")
    procurement = pd.read_csv(DATA / "fact_procurement.csv")
    dates = pd.read_csv(DATA / "dim_date.csv")
    return orders, plants, products, customers, suppliers, inventory, procurement, dates

def profile_data(name, df):
    return {
        "Dataset": name,
        "Rows": len(df),
        "Columns": len(df.columns),
        "DuplicateRows": int(df.duplicated().sum()),
        "MissingCells": int(df.isna().sum().sum())
    }

def clean_and_validate(orders, plants, products, customers, suppliers, inventory, procurement):
    quality = []
    quality.append(["Raw order rows", len(orders)])

    duplicate_lines = int(orders.duplicated(subset=["OrderLineID"]).sum())
    quality.append(["Duplicate OrderLineID", duplicate_lines])
    orders = orders.drop_duplicates(subset=["OrderLineID"], keep="first").copy()

    date_cols = [
        "OrderDate", "RequestedDeliveryDate", "ProductionStartDate",
        "ProductionCompleteDate", "DispatchDate", "ActualDeliveryDate"
    ]
    for col in date_cols:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    for col in ["IsLate", "IsPartialShipment", "IsFestivalOrder"]:
        orders[col] = as_bool(orders[col])

    valid_plants = set(plants["PlantID"])
    valid_products = set(products["ProductID"])
    valid_customers = set(customers["CustomerID"])

    invalid_plant = int((~orders["PlantID"].isin(valid_plants)).sum())
    invalid_product = int((~orders["ProductID"].isin(valid_products)).sum())
    invalid_customer = int((~orders["CustomerID"].isin(valid_customers)).sum())
    negative_qty = int((pd.to_numeric(orders["OrderQty"], errors="coerce") <= 0).sum())
    invalid_requested_date = int((orders["RequestedDeliveryDate"] < orders["OrderDate"]).sum())
    invalid_actual_date = int((orders["ActualDeliveryDate"] < orders["OrderDate"]).sum())

    quality += [
        ["Invalid PlantID", invalid_plant],
        ["Invalid ProductID", invalid_product],
        ["Invalid CustomerID", invalid_customer],
        ["Non-positive OrderQty", negative_qty],
        ["Requested date before order date", invalid_requested_date],
        ["Actual delivery before order date", invalid_actual_date],
    ]

    orders["OrderQty"] = pd.to_numeric(orders["OrderQty"], errors="coerce")
    orders["OrderValue"] = pd.to_numeric(orders["OrderValue"], errors="coerce")
    orders = orders[
        orders["PlantID"].isin(valid_plants)
        & orders["ProductID"].isin(valid_products)
        & orders["CustomerID"].isin(valid_customers)
        & orders["OrderQty"].gt(0)
        & orders["OrderDate"].notna()
        & orders["RequestedDeliveryDate"].ge(orders["OrderDate"])
        & (orders["ActualDeliveryDate"].isna() | orders["ActualDeliveryDate"].ge(orders["OrderDate"]))
    ].copy()

    q1, q3 = orders["OrderValue"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    orders["OrderValueOutlierFlag"] = orders["OrderValue"] > upper
    quality.append(["Order value IQR outliers retained", int(orders["OrderValueOutlierFlag"].sum())])

    inventory["StockoutFlag"] = as_bool(inventory["StockoutFlag"])
    procurement["IsLateDelivery"] = as_bool(procurement["IsLateDelivery"])
    for c in ["PODate", "ExpectedDeliveryDate", "ActualDeliveryDate"]:
        procurement[c] = pd.to_datetime(procurement[c], errors="coerce")

    quality.append(["Clean order rows", len(orders)])
    return orders, inventory, procurement, pd.DataFrame(quality, columns=["Check", "Count"])

def build_analytical_table(orders, plants, products, customers):
    df = (
        orders
        .merge(plants, on="PlantID", how="left", validate="many_to_one")
        .merge(products, on="ProductID", how="left", validate="many_to_one", suffixes=("", "_Product"))
        .merge(
            customers[["CustomerID", "CustomerType", "SalesChannel", "Region"]],
            on="CustomerID", how="left", validate="many_to_one",
            suffixes=("", "_Customer")
        )
    )

    df["RequestedLeadDays"] = (df["RequestedDeliveryDate"] - df["OrderDate"]).dt.days
    df["OrderCycleDays"] = (df["ActualDeliveryDate"] - df["OrderDate"]).dt.days
    df["DeliveryDelayDays"] = (
        df["ActualDeliveryDate"] - df["RequestedDeliveryDate"]
    ).dt.days.clip(lower=0)
    reference_date = df["OrderDate"].max() + pd.Timedelta(days=1)
    df["OrderAgeingDays"] = np.where(
        df["ActualDeliveryDate"].notna(),
        (df["ActualDeliveryDate"] - df["OrderDate"]).dt.days,
        (reference_date - df["OrderDate"]).dt.days
    )
    df["OrderMonth"] = df["OrderDate"].dt.month
    df["OrderYear"] = df["OrderDate"].dt.year
    df["OrderQuarter"] = "Q" + df["OrderDate"].dt.quarter.astype(str)
    df["OrderYearMonth"] = df["OrderDate"].dt.to_period("M").astype(str)
    df["PlantCapacityRisk"] = np.where(df["CapacityUnitsPerDay"] < 150, "High", "Normal")
    return df

def calculate_kpis(df, inventory, procurement):
    delivered = df[df["OrderStatus"].eq("Delivered")].copy()
    on_time = ~delivered["IsLate"]
    in_full = ~delivered["IsPartialShipment"]
    otif_flag = on_time & in_full

    metrics = {
        "Total Orders": len(df),
        "Total Order Value": df["OrderValue"].sum(),
        "Delivered Orders": len(delivered),
        "Pending Orders": int(df["OrderStatus"].isin(["Dispatched", "In Production"]).sum()),
        "Delayed Delivered Orders": int(delivered["IsLate"].sum()),
        "Delay %": 100 * delivered["IsLate"].mean(),
        "OTIF %": 100 * otif_flag.mean(),
        "On-Time Delivery %": 100 * on_time.mean(),
        "Partial Shipment Rate %": 100 * delivered["IsPartialShipment"].mean(),
        "Cancellation Rate %": 100 * df["OrderStatus"].eq("Cancelled").mean(),
        "Avg Order Cycle Days": delivered["OrderCycleDays"].mean(),
        "Avg Delivery Delay Days": delivered.loc[delivered["IsLate"], "DeliveryDelayDays"].mean(),
        "Stockout Rate %": 100 * inventory["StockoutFlag"].mean(),
        "Supplier OTD %": 100 * (1 - procurement["IsLateDelivery"].mean()),
        "Procurement Fill Rate %": 100 * procurement["ReceivedQty"].sum() / procurement["OrderedQty"].sum(),
    }
    return pd.DataFrame({"KPI": metrics.keys(), "Value": metrics.values()})

def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(CHARTS / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)

def run_eda(df, plants, suppliers, inventory, procurement):
    delivered = df[df["OrderStatus"].eq("Delivered")].copy()

    monthly = df.groupby("OrderYearMonth").size()
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly.plot(ax=ax)
    ax.set_title("Monthly Order Trend")
    ax.set_xlabel("Year-Month"); ax.set_ylabel("Orders")
    save_chart(fig, "01_monthly_order_trend.png")

    monthly_delay = delivered.groupby("OrderYearMonth")["IsLate"].mean() * 100
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly_delay.plot(ax=ax)
    ax.set_title("Monthly Delay Percentage")
    ax.set_xlabel("Year-Month"); ax.set_ylabel("Delay %")
    save_chart(fig, "02_monthly_delay_pct.png")

    plant_delay = delivered.groupby("PlantName")["IsLate"].mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    plant_delay.plot(kind="barh", ax=ax)
    ax.set_title("Plant-wise Delay Percentage")
    ax.set_xlabel("Delay %"); ax.set_ylabel("Plant")
    save_chart(fig, "03_plant_delay.png")

    supplier_perf = (
        procurement.merge(suppliers, on="SupplierID", how="left", validate="many_to_one")
        .groupby("SupplierName")["IsLateDelivery"].mean().mul(100).sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    supplier_perf.plot(kind="barh", ax=ax)
    ax.set_title("Supplier Late Delivery Percentage")
    ax.set_xlabel("Late Delivery %"); ax.set_ylabel("Supplier")
    save_chart(fig, "04_supplier_delay.png")

    category_delay = delivered.groupby("Category")["IsLate"].mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    category_delay.plot(kind="bar", ax=ax)
    ax.set_title("Product Category Delay Percentage")
    ax.set_xlabel("Category"); ax.set_ylabel("Delay %")
    save_chart(fig, "05_category_delay.png")

    reason = delivered.loc[delivered["IsLate"], "DelayReasonCode"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    reason.plot(kind="bar", ax=ax)
    ax.set_title("Delay Root Cause Breakdown")
    ax.set_xlabel("Delay Reason"); ax.set_ylabel("Late Orders")
    save_chart(fig, "06_delay_root_causes.png")

    priority_proxy = delivered.groupby("IsFestivalOrder")["IsLate"].mean().mul(100)
    fig, ax = plt.subplots(figsize=(7, 5))
    priority_proxy.rename(index={False:"Normal Season", True:"Festival Season"}).plot(kind="bar", ax=ax)
    ax.set_title("Delay Percentage: Festival vs Normal Season")
    ax.set_xlabel("Season"); ax.set_ylabel("Delay %")
    save_chart(fig, "07_festival_delay.png")

    stockout_by_plant = (
        inventory.merge(plants, on="PlantID", how="left", validate="many_to_one")
        .groupby("PlantName")["StockoutFlag"].mean().mul(100).sort_values()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    stockout_by_plant.plot(kind="barh", ax=ax)
    ax.set_title("Stockout Rate by Plant")
    ax.set_xlabel("Stockout %"); ax.set_ylabel("Plant")
    save_chart(fig, "08_stockout_by_plant.png")

    return {
        "plant_delay": plant_delay,
        "supplier_delay": supplier_perf,
        "category_delay": category_delay,
        "delay_reason": reason,
        "monthly_delay": monthly_delay,
        "stockout_by_plant": stockout_by_plant
    }

def train_models(df):
    model_df = df[df["OrderStatus"].eq("Delivered")].copy()

    # Only features available at booking/planning time: no actual delivery,
    # delay days, IsLate-derived columns, or post-delivery status fields.
    categorical = ["PlantName", "Category", "MaterialType", "CustomerType", "SalesChannel", "Region"]
    numeric = [
        "OrderQty", "OrderValue", "StandardLeadTimeDays", "RequestedLeadDays",
        "CapacityUnitsPerDay", "OrderMonth", "IsFestivalOrder"
    ]
    X = model_df[categorical + numeric].copy()
    X["IsFestivalOrder"] = X["IsFestivalOrder"].astype(int)
    y = model_df["IsLate"].astype(int)

    preprocessor = ColumnTransformer([
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical),
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=30, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

    results = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, prob)
        })
        fitted[name] = pipe

    results_df = pd.DataFrame(results).sort_values(["Recall", "F1", "ROC_AUC"], ascending=False)
    selected_name = results_df.iloc[0]["Model"]
    selected = fitted[selected_name]

    # Business-oriented threshold: alert when predicted delay probability >= 0.40.
    # This prioritizes recall for an early-warning use case.
    test_prob = selected.predict_proba(X_test)[:, 1]
    threshold = 0.40
    threshold_pred = (test_prob >= threshold).astype(int)
    threshold_metrics = pd.DataFrame([{
        "SelectedModel": selected_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, threshold_pred),
        "Precision": precision_score(y_test, threshold_pred, zero_division=0),
        "Recall": recall_score(y_test, threshold_pred, zero_division=0),
        "F1": f1_score(y_test, threshold_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, test_prob),
        "TN": confusion_matrix(y_test, threshold_pred)[0,0],
        "FP": confusion_matrix(y_test, threshold_pred)[0,1],
        "FN": confusion_matrix(y_test, threshold_pred)[1,0],
        "TP": confusion_matrix(y_test, threshold_pred)[1,1],
    }])

    # Score all non-cancelled orders as a demonstration of an early-warning queue.
    score_df = df[~df["OrderStatus"].eq("Cancelled")].copy()
    score_X = score_df[categorical + numeric].copy()
    score_X["IsFestivalOrder"] = score_X["IsFestivalOrder"].astype(int)
    score_df["Delay_Probability"] = selected.predict_proba(score_X)[:, 1]
    score_df["Predicted_Delay"] = score_df["Delay_Probability"] >= threshold
    score_df["Delay_Risk_Category"] = pd.cut(
        score_df["Delay_Probability"],
        bins=[-0.01, 0.40, 0.60, 0.80, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk", "Critical Risk"],
        right=False
    )

    alerts = score_df[
        ["OrderID", "PlantName", "Category", "OrderQty", "OrderValue",
         "Delay_Probability", "Predicted_Delay", "Delay_Risk_Category"]
    ].sort_values("Delay_Probability", ascending=False)

    return results_df, threshold_metrics, alerts, selected_name

def export_mis(df, kpi_df, eda, inventory, plants, suppliers, procurement, alerts):
    delivered = df[df["OrderStatus"].eq("Delivered")].copy()

    plant_perf = delivered.groupby("PlantName").agg(
        Total_Orders=("OrderID", "count"),
        Late_Orders=("IsLate", "sum"),
        Avg_Cycle_Days=("OrderCycleDays", "mean")
    )
    plant_perf["Delay_Pct"] = 100 * plant_perf["Late_Orders"] / plant_perf["Total_Orders"]
    plant_perf["OTD_Pct"] = 100 - plant_perf["Delay_Pct"]
    plant_perf = plant_perf.reset_index()

    supplier_perf = (
        procurement.merge(suppliers, on="SupplierID", how="left", validate="many_to_one")
        .groupby("SupplierName").agg(
            Total_POs=("PurchaseOrderID", "count"),
            Late_POs=("IsLateDelivery", "sum"),
            Ordered_Qty=("OrderedQty", "sum"),
            Received_Qty=("ReceivedQty", "sum")
        )
        .reset_index()
    )
    supplier_perf["Supplier_OTD_Pct"] = 100 * (1 - supplier_perf["Late_POs"] / supplier_perf["Total_POs"])
    supplier_perf["Fill_Rate_Pct"] = 100 * supplier_perf["Received_Qty"] / supplier_perf["Ordered_Qty"]

    inv_risk = (
        inventory.merge(plants, on="PlantID", how="left", validate="many_to_one")
        .groupby(["PlantName", "ProductID"]).agg(
            Stockout_Days=("StockoutFlag", "sum"),
            Snapshot_Days=("StockoutFlag", "count"),
            Avg_Closing_Stock=("ClosingStock", "mean"),
            Avg_Reorder_Point=("ReorderPoint", "mean")
        ).reset_index()
    )
    inv_risk["Stockout_Rate_Pct"] = 100 * inv_risk["Stockout_Days"] / inv_risk["Snapshot_Days"]
    inv_risk["Inventory_Risk"] = np.where(
        inv_risk["Stockout_Rate_Pct"] > 20, "Critical",
        np.where(inv_risk["Avg_Closing_Stock"] < inv_risk["Avg_Reorder_Point"], "High", "Normal")
    )

    delayed = delivered[delivered["IsLate"]].sort_values("DeliveryDelayDays", ascending=False)

    with pd.ExcelWriter(OUTPUT / "Supply_Chain_MIS_Report.xlsx", engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        plant_perf.to_excel(writer, sheet_name="Plant_Performance", index=False)
        supplier_perf.to_excel(writer, sheet_name="Supplier_Performance", index=False)
        delayed.head(10000).to_excel(writer, sheet_name="Delayed_Orders", index=False)
        alerts[alerts["Delay_Risk_Category"].isin(["High Risk", "Critical Risk"])].head(10000).to_excel(
            writer, sheet_name="High_Risk_Orders", index=False
        )
        inv_risk.to_excel(writer, sheet_name="Inventory_Risk", index=False)

    return plant_perf, supplier_perf, inv_risk

def main():
    orders, plants, products, customers, suppliers, inventory, procurement, dates = load_data()

    profiles = pd.DataFrame([
        profile_data("fact_orders", orders),
        profile_data("dim_plant", plants),
        profile_data("dim_product", products),
        profile_data("dim_customer", customers),
        profile_data("dim_supplier", suppliers),
        profile_data("fact_inventory", inventory),
        profile_data("fact_procurement", procurement),
        profile_data("dim_date", dates),
    ])
    profiles.to_csv(OUTPUT / "Data_Profile_Summary.csv", index=False)

    orders, inventory, procurement, quality = clean_and_validate(
        orders, plants, products, customers, suppliers, inventory, procurement
    )
    quality.to_csv(OUTPUT / "Data_Quality_Summary.csv", index=False)

    df = build_analytical_table(orders, plants, products, customers)
    df.to_csv(OUTPUT / "Analytical_Order_Table.csv", index=False)

    kpis = calculate_kpis(df, inventory, procurement)
    kpis.to_csv(OUTPUT / "SCM_KPI_Summary.csv", index=False)

    eda = run_eda(df, plants, suppliers, inventory, procurement)

    model_results, threshold_metrics, alerts, selected_model = train_models(df)
    model_results.to_csv(OUTPUT / "Model_Comparison.csv", index=False)
    threshold_metrics.to_csv(OUTPUT / "Selected_Model_Threshold_Metrics.csv", index=False)
    alerts.to_csv(OUTPUT / "High_Risk_Order_Alerts.csv", index=False)

    export_mis(df, kpis, eda, inventory, plants, suppliers, procurement, alerts)

    print("\nPROJECT RUN COMPLETE")
    print("=" * 70)
    print(kpis.to_string(index=False))
    print("\nMODEL COMPARISON")
    print(model_results.to_string(index=False))
    print("\nSELECTED MODEL:", selected_model)
    print("\nTHRESHOLD METRICS")
    print(threshold_metrics.to_string(index=False))
    print(f"\nOutputs: {OUTPUT}")
    print(f"Charts:  {CHARTS}")

if __name__ == "__main__":
    main()
