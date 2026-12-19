import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Order Return Risk Flagger",
    page_icon="📦",
    layout="wide"
)

st.title("📦 E-Commerce Order Return Risk Flagger")
st.write(
    "An AI-powered Machine Learning application "
    "to predict the risk of e-commerce order returns."
)

st.divider()

# -----------------------------------
# 2. DATASET CONFIGURATION
# -----------------------------------

FEATURES = [
    "product_category",
    "payment_method",
    "shipping_type",
    "order_value",
    "quantity",
    "discount_percent",
    "customer_previous_orders",
    "customer_return_rate",
    "delivery_days"
]

CATEGORICAL_FEATURES = [
    "product_category",
    "payment_method",
    "shipping_type"
]

NUMERICAL_FEATURES = [
    "order_value",
    "quantity",
    "discount_percent",
    "customer_previous_orders",
    "customer_return_rate",
    "delivery_days"
]

TARGET = "returned"

# -----------------------------------
# 3. GENERATE SAMPLE DATASET
# -----------------------------------

@st.cache_data
def generate_dataset():

    np.random.seed(42)

    n = 1500

    data = pd.DataFrame({

        "product_category": np.random.choice(
            ["Fashion", "Electronics", "Beauty",
             "Home", "Books"],
            n
        ),

        "payment_method": np.random.choice(
            ["COD", "UPI", "Card", "Wallet"],
            n
        ),

        "shipping_type": np.random.choice(
            ["Standard", "Express", "Same Day"],
            n
        ),

        "order_value": np.random.randint(300, 15000, n),

        "quantity": np.random.randint(1, 6, n),

        "discount_percent": np.random.randint(0, 51, n),

        "customer_previous_orders": np.random.randint(0, 30, n),

        "customer_return_rate": np.random.uniform(0, 1, n),

        "delivery_days": np.random.randint(1, 11, n)

    })

    # Create a sample return-risk relationship
    risk_score = (
        0.8 * (data["customer_return_rate"]) +
        0.25 * (data["payment_method"] == "COD") +
        0.20 * (data["product_category"] == "Fashion") +
        0.15 * (data["discount_percent"] > 30) +
        0.15 * (data["delivery_days"] > 6) +
        0.10 * (data["quantity"] > 3) -
        0.15 * (data["customer_previous_orders"] > 15)
    )

    probability = 1 / (1 + np.exp(-(risk_score * 3 - 1.4)))

    data[TARGET] = np.random.binomial(1, probability)

    return data


# -----------------------------------
# 4. DATASET LOADING
# -----------------------------------

st.sidebar.header("⚙️ Dataset Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload your training CSV",
    type=["csv"]
)

dataset_url = st.sidebar.text_input(
    "Or enter a CSV URL",
    placeholder="https://example.com/data.csv"
)

try:

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)
        dataset_source = "Uploaded CSV"

    elif dataset_url.strip():

        df = pd.read_csv(dataset_url.strip())
        dataset_source = "URL Dataset"

    else:

        df = generate_dataset()
        dataset_source = "Generated Sample Dataset"

except Exception as e:

    st.error(f"Dataset loading error: {e}")
    st.stop()


# -----------------------------------
# 5. DATA VALIDATION
# -----------------------------------

missing_columns = [
    col for col in FEATURES + [TARGET]
    if col not in df.columns
]

if missing_columns:

    st.error(
        "Your CSV is missing these required columns: "
        + ", ".join(missing_columns)
    )

    st.info(
        "Use the sample dataset download below as a template. "
        "Your target column must be named 'returned' "
        "and contain 0 or 1."
    )

    st.stop()

df = df[FEATURES + [TARGET]].copy()

for col in NUMERICAL_FEATURES:

    df[col] = pd.to_numeric(df[col], errors="coerce")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

df = df.dropna()

df = df[df[TARGET].isin([0, 1])]

df[TARGET] = df[TARGET].astype(int)

if len(df) < 30 or df[TARGET].nunique() != 2:

    st.error(
        "The dataset needs at least 30 valid rows "
        "and both return classes (0 and 1)."
    )

    st.stop()

if (df[NUMERICAL_FEATURES] < 0).any().any():

    st.error("Numerical features cannot contain negative values.")

    st.stop()

if (df["customer_return_rate"] > 1).any():

    st.error("Customer return rate must be between 0 and 1.")

    st.stop()


# -----------------------------------
# 6. DATASET INFORMATION
# -----------------------------------

st.subheader("📊 Dataset Overview")

st.caption(f"Dataset source: {dataset_source}")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", len(df))

col2.metric(
    "Returned Orders",
    int(df[TARGET].sum())
)

col3.metric(
    "Non-Returned Orders",
    int((df[TARGET] == 0).sum())
)

col4.metric(
    "Return Rate",
    f"{df[TARGET].mean() * 100:.2f}%"
)

with st.expander("View Dataset"):

    st.dataframe(df.head(100), use_container_width=True)

# Download dataset template
st.download_button(
    "⬇️ Download Sample Dataset CSV",
    data=generate_dataset().to_csv(index=False),
    file_name="ecommerce_orders_sample.csv",
    mime="text/csv"
)

st.divider()


# -----------------------------------
# 7. DATA VISUALIZATION
# -----------------------------------

st.subheader("📈 Return Analysis")

chart1, chart2 = st.columns(2)

with chart1:

    st.write("Return Distribution")

    return_counts = (
        df[TARGET]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    return_chart = pd.DataFrame({
        "Order Status": ["Not Returned", "Returned"],
        "Orders": return_counts.values
    })

    st.bar_chart(
        return_chart.set_index("Order Status")
    )

with chart2:

    st.write("Category-wise Return Rate")

    category_rate = (
        df.groupby("product_category")[TARGET]
        .mean() * 100
    )

    st.bar_chart(category_rate)

st.divider()


# -----------------------------------
# 8. MACHINE LEARNING PREPROCESSING
# -----------------------------------

X = df[FEATURES]

y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        ),

        (
            "numerical",
            StandardScaler(),
            NUMERICAL_FEATURES
        )

    ]
)


# -----------------------------------
# 9. RANDOM FOREST MODEL
# -----------------------------------

model = Pipeline([

    (
        "preprocessor",
        preprocessor
    ),

    (
        "classifier",
        RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight="balanced"
        )
    )

])

# Train model
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


# -----------------------------------
# 10. MODEL PERFORMANCE
# -----------------------------------

st.subheader("🤖 Machine Learning Performance")

m1, m2, m3 = st.columns(3)

m1.metric(
    "Model Accuracy",
    f"{accuracy * 100:.2f}%"
)

m2.metric(
    "Training Orders",
    len(X_train)
)

m3.metric(
    "Testing Orders",
    len(X_test)
)

with st.expander("View Classification Report"):

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

with st.expander("View Confusion Matrix"):

    cm = confusion_matrix(y_test, y_pred)

    st.write(pd.DataFrame(
        cm,
        index=["Actual Not Returned", "Actual Returned"],
        columns=["Predicted Not Returned", "Predicted Returned"]
    ))

st.divider()


# -----------------------------------
# 11. ORDER RETURN RISK PREDICTION
# -----------------------------------

st.subheader("🔍 Predict New Order Return Risk")

st.write(
    "Enter the order details below to predict its return risk."
)

with st.form("prediction_form"):

    c1, c2, c3 = st.columns(3)

    with c1:

        product_category = st.selectbox(
            "Product Category",
            ["Fashion", "Electronics", "Beauty",
             "Home", "Books"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            ["COD", "UPI", "Card", "Wallet"]
        )

        shipping_type = st.selectbox(
            "Shipping Type",
            ["Standard", "Express", "Same Day"]
        )

    with c2:

        order_value = st.number_input(
            "Order Value (₹)",
            min_value=1,
            max_value=1000000,
            value=2500
        )

        quantity = st.number_input(
            "Product Quantity",
            min_value=1,
            max_value=100,
            value=2
        )

        discount_percent = st.slider(
            "Discount Percentage",
            0,
            100,
            10
        )

    with c3:

        customer_previous_orders = st.number_input(
            "Previous Orders",
            min_value=0,
            max_value=10000,
            value=5
        )

        customer_return_rate = st.slider(
            "Customer Previous Return Rate",
            0.0,
            1.0,
            0.2,
            step=0.05
        )

        delivery_days = st.number_input(
            "Expected Delivery Days",
            min_value=1,
            max_value=100,
            value=4
        )

    submitted = st.form_submit_button(
        "🚀 Predict Return Risk",
        use_container_width=True
    )


# -----------------------------------
# 12. DISPLAY PREDICTION
# -----------------------------------

if submitted:

    new_order = pd.DataFrame([{

        "product_category": product_category,

        "payment_method": payment_method,

        "shipping_type": shipping_type,

        "order_value": order_value,

        "quantity": quantity,

        "discount_percent": discount_percent,

        "customer_previous_orders": customer_previous_orders,

        "customer_return_rate": customer_return_rate,

        "delivery_days": delivery_days

    }])

    prediction = model.predict(new_order)[0]

    probabilities = model.predict_proba(new_order)[0]

    return_probability = probabilities[
        list(model.classes_).index(1)
    ]

    risk_percentage = return_probability * 100

    st.divider()

    st.subheader("📋 Prediction Result")

    result1, result2 = st.columns(2)

    result1.metric(
        "Return Probability",
        f"{risk_percentage:.2f}%"
    )

    if risk_percentage >= 70:

        result2.error("🔴 HIGH RETURN RISK")

        st.warning(
            "Recommended action: Review this order "
            "before dispatch and verify order details."
        )

    elif risk_percentage >= 40:

        result2.warning("🟡 MEDIUM RETURN RISK")

        st.info(
            "Recommended action: Monitor this order "
            "and verify delivery information."
        )

    else:

        result2.success("🟢 LOW RETURN RISK")

        st.info(
            "Recommended action: Process this order "
            "through the normal fulfillment workflow."
        )

    st.progress(float(return_probability))

    st.write(
        f"Predicted class: "
        f"{'Returned' if prediction == 1 else 'Not Returned'}"
    )

    st.caption(
        "The probability is a model estimate, not a guarantee "
        "that an order will be returned."
    )

    st.subheader("Order Details")

    st.dataframe(
        new_order,
        use_container_width=True
    )

st.divider()

# -----------------------------------
# 13. FOOTER
# -----------------------------------

st.caption(
    "E-Commerce Order Return Risk Flagger | "
    "Python • Pandas • Scikit-learn • Streamlit"
)

st.caption(
    "Educational ML project using synthetic sample data "
    "unless an external dataset is uploaded."
)
