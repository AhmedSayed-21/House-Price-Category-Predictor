import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
from groq import Groq
from dotenv import load_dotenv

# --- 1. Load Assets ---
@st.cache_resource
def load_assets():
    reg_model = joblib.load('house_price_model.pkl')
    clf_pipeline = joblib.load('house_cluster_classifier.pkl')
    reg_info = joblib.load('reg_info.pkl')
    return reg_model, clf_pipeline, reg_info

reg_model, clf_pipeline, reg_info = load_assets()
load_dotenv()
city_map = reg_info['city_map']
reg_features = reg_info['features_order']
clf_features = clf_pipeline.feature_names_in_
median_market_price = reg_info.get('median_price', 500000)

# --- 2. AI Analysis Function ---
# --- 2. AI Analysis Function ---
def get_ai_explanation(features, price, category):
    all_specs = "\n".join([f"- {k.replace('_', ' ').title()}: {v}" for k, v in features.items()])
    
    prompt = f"""
    Act as an expert real estate analyst. 
    Analyze the following property data and provide a professional insight.

    Property Summary:
    - Predicted Valuation: ${price:,.0f}
    - Market Category: {category}
    - Regional Median Price: ${median_market_price:,.0f}

    Full Technical Specifications:
    {all_specs}

    Output strictly in this format:
    1. Reason for value: (Analyze how features like location, size, age, and luxury factors like waterfront/view justify the price in 2 sentences).
    2. Verdict: (Fair, High, or Low) compared to market median and specs.
    """
    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return "API Key missing. Please check your .env file."
            
        client = Groq(api_key=api_key)
        
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"AI Analysis currently unavailable: {e}"

# --- 3. User Interface ---
st.title("🏡 House Price & Category Predictor")

col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", list(city_map.keys()))
    sqft_living = st.number_input("Living Area (sqft)", value=2000)
    bedrooms = st.number_input("Bedrooms", value=3)
    bathrooms = st.number_input("Bathrooms", value=2.0)
    house_age = st.number_input("House Age (Years)", value=10) # Input for Age

with col2:
    sqft_above = st.number_input("Sqft Above", value=1500)
    sqft_basement = st.number_input("Sqft Basement", value=500) # Input for Basement
    is_renovated = st.selectbox("Is Renovated?", [0, 1]) # Input for Renovation Status
    floors = st.number_input("Floors", value=1.0)
    sqft_lot = st.number_input("Lot Area (sqft)", value=5000)
    condition = st.slider("Condition", 1, 5, 3)
    waterfront = st.selectbox("Waterfront", [0, 1])
    view = st.slider("View", 0, 4, 0)

# --- 4. Prediction Logic ---
if st.button("Predict & Analyze"):
    city_enc = city_map[city]
    
    # Input dictionary using the exact variable names from UI
    input_dict = {
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sqft_living': sqft_living,
        'sqft_lot': sqft_lot,
        'floors': floors,
        'waterfront': waterfront,
        'view': view,
        'condition': condition,
        'sqft_above': sqft_above,
        'sqft_basement': sqft_basement,
        'city_enc': city_enc,
        'house_age': house_age,
        'is_renovated': is_renovated
    }
    
    # Aligning data with model expectations
    df_reg = pd.DataFrame([input_dict]).reindex(columns=reg_features, fill_value=0)
    df_clf = pd.DataFrame([input_dict]).reindex(columns=clf_features, fill_value=0)

    # 1. Price Prediction
    pred_log = reg_model.predict(df_reg)[0]
    final_price = np.expm1(pred_log) 

    # 2. Category Prediction
    category = clf_pipeline.predict(df_clf)[0]
    cat_names = {0: "Budget", 1: "Standard", 2: "Luxury"}
    category_label = cat_names.get(category, f"Category {category}")

    # --- 5. Display Results ---
    st.divider()
    res_col1, res_col2 = st.columns(2)
    res_col1.metric("Predicted Price", f"${final_price:,.2f}")
    res_col2.metric("House Category", category_label)

    st.subheader("🤖 AI Real Estate Analysis")
    with st.spinner("Analyzing..."):
        analysis = get_ai_explanation(input_dict, final_price, category_label)
        st.write(analysis)