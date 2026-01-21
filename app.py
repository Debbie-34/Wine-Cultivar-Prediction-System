import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Wine Cultivar Prediction",
    page_icon="🍷",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #8B0000;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        text-align: center;
        margin-top: 2rem;
    }
    .cultivar-0 {
        background-color: #ffebee;
        color: #c62828;
    }
    .cultivar-1 {
        background-color: #e8f5e9;
        color: #2e7d32;
    }
    .cultivar-2 {
        background-color: #e3f2fd;
        color: #1565c0;
    }
    </style>
""", unsafe_allow_html=True)

# Load the trained model, scaler, and feature names
@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load('model/wine_cultivar_model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        feature_names = joblib.load('model/feature_names.pkl')
        return model, scaler, feature_names
    except FileNotFoundError:
        st.error("Model files not found! Please ensure the model is trained and saved in the 'model' folder.")
        return None, None, None

model, scaler, feature_names = load_model_artifacts()

# App title
st.markdown('<h1 class="main-header">🍷 Wine Cultivar Origin Prediction System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict wine cultivar based on chemical properties</p>', unsafe_allow_html=True)

if model is not None and scaler is not None and feature_names is not None:
    
    # Information about the model
    with st.expander("ℹ️ About this Application"):
        st.write("""
        This application predicts the cultivar (origin) of wine based on its chemical properties.
        
        **Features Used:**
        - Alcohol
        - Malic Acid
        - Total Phenols
        - Flavanoids
        - Color Intensity
        - Proline
        
        **Machine Learning Algorithm:** Random Forest Classifier
        
        **Cultivars:**
        - Cultivar 0
        - Cultivar 1
        - Cultivar 2
        """)
    
    st.markdown("---")
    
    # Create two columns for input
    st.subheader("Enter Wine Chemical Properties")
    
    col1, col2 = st.columns(2)
    
    with col1:
        alcohol = st.number_input(
            "Alcohol (%)",
            min_value=10.0,
            max_value=15.0,
            value=13.0,
            step=0.1,
            help="Alcohol content in percentage"
        )
        
        malic_acid = st.number_input(
            "Malic Acid (g/L)",
            min_value=0.0,
            max_value=6.0,
            value=2.0,
            step=0.1,
            help="Malic acid concentration"
        )
        
        total_phenols = st.number_input(
            "Total Phenols",
            min_value=0.5,
            max_value=4.0,
            value=2.5,
            step=0.1,
            help="Total phenolic content"
        )
    
    with col2:
        flavanoids = st.number_input(
            "Flavanoids",
            min_value=0.0,
            max_value=6.0,
            value=2.5,
            step=0.1,
            help="Flavanoid content"
        )
        
        color_intensity = st.number_input(
            "Color Intensity",
            min_value=1.0,
            max_value=13.0,
            value=5.0,
            step=0.1,
            help="Color intensity measurement"
        )
        
        proline = st.number_input(
            "Proline (mg/L)",
            min_value=200.0,
            max_value=1700.0,
            value=1000.0,
            step=10.0,
            help="Proline content"
        )
    
    st.markdown("---")
    
    # Predict button
    if st.button("🔍 Predict Cultivar", use_container_width=True):
        
        # Prepare input data
        input_data = np.array([[
            alcohol,
            malic_acid,
            total_phenols,
            flavanoids,
            color_intensity,
            proline
        ]])
        
        # Create DataFrame with feature names
        input_df = pd.DataFrame(input_data, columns=feature_names)
        
        # Scale the input
        input_scaled = scaler.transform(input_df)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Display results
        cultivar_names = {
            0: "Cultivar 0",
            1: "Cultivar 1",
            2: "Cultivar 2"
        }
        
        cultivar_class = f"cultivar-{prediction}"
        
        st.markdown(f"""
            <div class="prediction-box {cultivar_class}">
                <h2>Predicted Wine Cultivar</h2>
                <h1 style="margin: 1rem 0;">{cultivar_names[prediction]}</h1>
                <p style="font-size: 1.1rem;">Confidence: {prediction_proba[prediction]*100:.2f}%</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Show probability distribution
        st.subheader("Prediction Confidence Distribution")
        prob_df = pd.DataFrame({
            'Cultivar': [cultivar_names[i] for i in range(3)],
            'Probability': prediction_proba * 100
        })
        st.bar_chart(prob_df.set_index('Cultivar'))
        
        # Show input summary
        with st.expander("📊 Input Summary"):
            st.dataframe(input_df.T, use_container_width=True)

else:
    st.error("⚠️ Unable to load model. Please check if model files exist in the 'model' folder.")
    
# Footer
st.markdown("---")
st.markdown("""
    <p style="text-align: center; color: #777;">
    Wine Cultivar Prediction System | Machine Learning Project
    </p>
""", unsafe_allow_html=True)