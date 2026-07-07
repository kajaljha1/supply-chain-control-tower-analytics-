# Supply Chain Control Tower & Order Fulfilment Analytics

A Python-based portfolio project that simulates an end-to-end supply chain analytics and early-warning solution for a modular kitchen and furniture manufacturer.

> **Portfolio disclosure:** This is a self-directed learning project built with synthetic data. It is not based on confidential or real company data.

## Business Problem

Management lacks a consolidated view of order fulfilment, plant performance, procurement delays, inventory stockouts, and orders at risk of late delivery. The objective is to move from reactive reporting to proactive exception management.

## Solution

The project builds a Python analytics pipeline that:

- Generates realistic synthetic supply chain data
- Profiles, cleans, and validates transactional data
- Combines order data with plant, product, and customer master data
- Engineers operational features
- Calculates supply chain KPIs
- Performs exploratory and root-cause analysis
- Compares three classification models for order-delay prediction
- Creates a probability-based early-warning queue
- Exports an automated multi-sheet MIS workbook
- Provides a Streamlit Control Tower dashboard

## Data Model

The project contains eight datasets:

| Dataset | Purpose |
|---|---|
| fact_orders | Order and fulfilment transactions |
| fact_inventory | Plant-product inventory snapshots |
| fact_procurement | Supplier purchase-order performance |
| dim_plant | Plant master and capacity |
| dim_product | Product, category, material, price and lead time |
| dim_customer | Customer segment, region and sales channel |
| dim_supplier | Supplier and material master |
| dim_date | Calendar and festival-season attributes |

The generated data contains 50,000 order lines, 36,200 inventory snapshots, 5,000 procurement records, 4 plants, 50 products, 200 customers, and 15 suppliers.

## Analytics Workflow

`Raw Data → Data Profiling → Data Cleaning & Validation → Controlled Merges → Feature Engineering → KPI Analysis → EDA → Root Cause Analysis → ML Model Comparison → Delay Risk Scoring → Automated MIS`

### Data Quality and Validation

The pipeline checks:

- Duplicate OrderLineID values
- Missing values
- Invalid plant, product, and customer keys
- Non-positive order quantities
- Requested delivery dates before order dates
- Actual delivery dates before order dates
- Order-value outliers using the IQR method

Outliers are flagged instead of blindly deleted because a high-value order may be a valid business transaction.

Merges use `validate="many_to_one"` where master-data relationships are expected. This helps detect accidental key duplication and protects analytical row integrity.

## Feature Engineering

Key analytical features include:

- RequestedLeadDays
- OrderCycleDays
- DeliveryDelayDays
- OrderAgeingDays
- OrderMonth
- OrderYear
- OrderQuarter
- OrderYearMonth
- PlantCapacityRisk

Features used for machine learning are restricted to information available at booking or planning time. ActualDeliveryDate, DeliveryDelayDays, and OTIF-derived outcomes are excluded to avoid data leakage.

## Supply Chain KPIs

The pipeline calculates:

- Total Orders
- Total Order Value
- Delivered Orders
- Pending Orders
- Delayed Delivered Orders
- Delay %
- OTIF %
- On-Time Delivery %
- Partial Shipment Rate %
- Cancellation Rate %
- Average Order Cycle Days
- Average Delivery Delay Days
- Stockout Rate %
- Supplier OTD %
- Procurement Fill Rate %

**OTIF** is defined as delivered on time and in full. In this synthetic project, `IsPartialShipment = False` is used as the in-full condition.

## Exploratory and Root-Cause Analysis

Python visualizations analyze:

- Monthly order trends
- Monthly delay percentage
- Plant-wise delay performance
- Supplier late-delivery performance
- Product-category delay performance
- Delay root-cause concentration
- Festival-season delay behaviour
- Plant-level stockout rates

The synthetic data intentionally contains realistic operational patterns such as a lower-capacity plant, unreliable suppliers, stockout-prone SKUs, and festival demand spikes. These patterns make the project suitable for root-cause and exception analysis.

## Machine Learning: Order Delay Prediction

### Business Objective

Predict whether an order is at risk of late delivery so operations can intervene before the promised date.

### Models Compared

- Logistic Regression
- Decision Tree
- Random Forest

The QA-tested model comparison produced approximately:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.670 | 0.217 | 0.564 | 0.313 | 0.654 |
| Decision Tree | 0.648 | 0.202 | 0.557 | 0.297 | 0.627 |
| Random Forest | 0.706 | 0.228 | 0.504 | 0.314 | 0.650 |

### Model Selection

The pipeline prioritizes **recall**, followed by F1 and ROC-AUC, because missing a genuinely delayed order is costly in an early-warning use case. Based on the tested results, **Logistic Regression is selected**.

### Early-Warning Threshold

The selected model is evaluated at a probability threshold of **0.40**. At this threshold, recall for delayed orders is approximately **77.5%** in the QA-tested run.

This deliberately increases the number of alerts. The business trade-off is acceptable for a control-tower workflow where an analyst or operations team reviews high-risk exceptions before intervention.

Risk bands:

- Critical Risk: probability >= 80%
- High Risk: 60% to <80%
- Medium Risk: 40% to <60%
- Low Risk: <40%

## Automated MIS

The Python pipeline exports `Supply_Chain_MIS_Report.xlsx` with six sheets:

1. Executive_Summary
2. Plant_Performance
3. Supplier_Performance
4. Delayed_Orders
5. High_Risk_Orders
6. Inventory_Risk

This demonstrates a repeatable MIS workflow from data validation to KPI calculation and exception reporting.

## Streamlit Control Tower

The Streamlit application displays:

- Total Orders
- Order Value
- Delay %
- OTIF %
- Monthly order trend
- Plant delay performance
- Delay root causes
- ML model comparison
- High-risk order alerts

Filters are available for plant, product category, and order status.

## Project Structure

```text
SC_Control_Tower_Final/
├── data/
├── output/
│   └── charts/
├── generate_data.py
├── supply_chain_analysis.py
├── app.py
├── requirements.txt
├── QA_REPORT.csv
└── README.md
```

## How to Run

Create a virtual environment if preferred, then install dependencies:

```bash
pip install -r requirements.txt
```

Generate the synthetic datasets:

```bash
python generate_data.py
```

Run the full analytics and ML pipeline:

```bash
python supply_chain_analysis.py
```

Launch the Control Tower dashboard:

```bash
streamlit run app.py
```

## Key Files

- `generate_data.py` — synthetic data generation
- `supply_chain_analysis.py` — profiling, cleaning, validation, transformation, KPIs, EDA, ML, alerts, and MIS automation
- `app.py` — Streamlit Control Tower
- `QA_REPORT.csv` — execution and integrity checks
- `output/Supply_Chain_MIS_Report.xlsx` — automated MIS output

## Interview Summary

> I built a Python-based Supply Chain Control Tower portfolio project using synthetic order, inventory, procurement, and master data. I first profiled and validated the data, then used controlled joins to build an analytical order table. I engineered operational features, calculated KPIs such as OTIF, OTD, stockout rate and supplier OTD, and performed root-cause analysis of order delays. I then compared Logistic Regression, Decision Tree and Random Forest models for delay prediction. Because the business use case was early warning, I prioritized recall and used a 0.40 probability threshold, achieving approximately 77.5% recall for delayed orders in the test data. Finally, I converted predictions into risk categories and automated a six-sheet supply chain MIS report.

## Tech Stack

Python · pandas · NumPy · Matplotlib · scikit-learn · Streamlit · Excel/openpyxl

## Author

**Kajal Jha**  
Data Analyst | MIS | Reporting Automation | Python | Power BI | Supply Chain Analytics
