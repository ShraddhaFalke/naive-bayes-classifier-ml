import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------

st.set_page_config(
    page_title="Adult Income Prediction",
    page_icon="💼",
    layout="wide"
)

# ------------------------------------------------------
# CUSTOM CSS
# ------------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0E1117;
        color: white;
    }

    .title {
        font-size: 45px;
        font-weight: bold;
        color: #00E5FF;
        text-align: center;
    }

    .subtext {
        text-align: center;
        color: #CFCFCF;
        font-size: 20px;
        margin-bottom: 30px;
    }

    .footer {
        text-align: center;
        color: #AAAAAA;
        padding-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------------
# TITLE
# ------------------------------------------------------

st.markdown(
    '<p class="title">💼 Adult Income Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtext">Predict whether income exceeds 50K/year using Machine Learning</p>',
    unsafe_allow_html=True
)

# ------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------

@st.cache_data
def load_data():

    column_names = [
        'age',
        'workclass',
        'fnlwgt',
        'education',
        'education_num',
        'marital_status',
        'occupation',
        'relationship',
        'race',
        'sex',
        'capital_gain',
        'capital_loss',
        'hours_per_week',
        'native_country',
        'income'
    ]

    df = pd.read_csv(
        "adult.csv",
        header=None,
        names=column_names
    )

    return df


df = load_data()

# ------------------------------------------------------
# DATA CLEANING
# ------------------------------------------------------

df.replace(' ?', np.nan, inplace=True)
df.replace('?', np.nan, inplace=True)

df.dropna(inplace=True)

# Remove extra spaces
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip()

# ------------------------------------------------------
# ENCODING
# ------------------------------------------------------

label_encoders = {}

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    label_encoders[col] = le

# ------------------------------------------------------
# SPLIT DATA
# ------------------------------------------------------

X = df.drop(columns=['income'])
y = df['income']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------------------------
# MODEL TRAINING
# ------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------------------------------
# MODEL ACCURACY
# ------------------------------------------------------

prediction_test = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction_test)

# ------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------

st.sidebar.title("📊 Model Information")

st.sidebar.success(f"Model Accuracy: {accuracy:.2f}")

st.sidebar.info(
    """
    This application predicts whether a person's income
    is greater than 50K/year based on census information.
    """
)

# ------------------------------------------------------
# USER INPUT SECTION
# ------------------------------------------------------

st.header("📝 Enter User Details")

col1, col2 = st.columns(2)

with col1:

    age = st.slider("Age", 18, 90, 30)

    workclass = st.selectbox(
        "Workclass",
        label_encoders['workclass'].classes_
    )

    education = st.selectbox(
        "Education",
        label_encoders['education'].classes_
    )

    education_num = st.slider(
        "Education Number",
        1,
        16,
        10
    )

    marital_status = st.selectbox(
        "Marital Status",
        label_encoders['marital_status'].classes_
    )

    occupation = st.selectbox(
        "Occupation",
        label_encoders['occupation'].classes_
    )

    relationship = st.selectbox(
        "Relationship",
        label_encoders['relationship'].classes_
    )

with col2:

    race = st.selectbox(
        "Race",
        label_encoders['race'].classes_
    )

    sex = st.selectbox(
        "Sex",
        label_encoders['sex'].classes_
    )

    capital_gain = st.number_input(
        "Capital Gain",
        value=0
    )

    capital_loss = st.number_input(
        "Capital Loss",
        value=0
    )

    hours_per_week = st.slider(
        "Hours Per Week",
        1,
        100,
        40
    )

    native_country = st.selectbox(
        "Native Country",
        label_encoders['native_country'].classes_
    )

    fnlwgt = st.number_input(
        "Final Weight (fnlwgt)",
        value=100000
    )

# ------------------------------------------------------
# INPUT DATAFRAME
# ------------------------------------------------------

input_data = pd.DataFrame({

    'age': [age],

    'workclass': [
        label_encoders['workclass'].transform([workclass])[0]
    ],

    'fnlwgt': [fnlwgt],

    'education': [
        label_encoders['education'].transform([education])[0]
    ],

    'education_num': [education_num],

    'marital_status': [
        label_encoders['marital_status'].transform([marital_status])[0]
    ],

    'occupation': [
        label_encoders['occupation'].transform([occupation])[0]
    ],

    'relationship': [
        label_encoders['relationship'].transform([relationship])[0]
    ],

    'race': [
        label_encoders['race'].transform([race])[0]
    ],

    'sex': [
        label_encoders['sex'].transform([sex])[0]
    ],

    'capital_gain': [capital_gain],

    'capital_loss': [capital_loss],

    'hours_per_week': [hours_per_week],

    'native_country': [
        label_encoders['native_country'].transform([native_country])[0]
    ]

})

# ------------------------------------------------------
# PREDICTION
# ------------------------------------------------------

st.markdown("---")

if st.button("🔍 Predict Income"):

    prediction = model.predict(input_data)[0]

    result = label_encoders['income'].inverse_transform(
        [prediction]
    )[0]

    if result == '>50K':

        st.success("✅ Prediction: Income is Greater Than 50K")

        st.balloons()

    else:

        st.warning("⚠️ Prediction: Income is Less Than or Equal To 50K")

# ------------------------------------------------------
# FOOTER
# ------------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <h4>🚀 Developed by Shraddha Falke</h4>
    </div>
    """,
    unsafe_allow_html=True
)