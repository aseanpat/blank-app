import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="ML Drag & Drop App", layout="wide")
st.title("🤖 Linear Regression ML App with Drag & Drop")

# File upload with drag and drop
uploaded_file = st.file_uploader(
    "Drag and drop your CSV file here",
    type=['csv'],
    help="Upload a CSV file to train a Linear Regression model"
)

if uploaded_file is not None:
    # Load data
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
        
        # Display data preview
        st.subheader("📊 Data Preview")
        st.dataframe(df.head())
        
        # Data info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", df.shape[0])
        with col2:
            st.metric("Columns", df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        # Select features and target
        st.subheader("🎯 Select Features and Target")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_columns) >= 2:
            col1, col2 = st.columns(2)
            
            with col1:
                features = st.multiselect(
                    "Select Feature Columns (X)",
                    numeric_columns,
                    default=numeric_columns[:-1]
                )
            
            with col2:
                target = st.selectbox(
                    "Select Target Column (y)",
                    numeric_columns,
                    index=len(numeric_columns)-1
                )
            
            if features and target and target not in features:
                # Prepare data
                X = df[features]
                y = df[target]
                
                # Train/test split
                test_size = st.slider("Test Size", 0.1, 0.5, 0.2)
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42
                )
                
                # Train model
                model = LinearRegression()
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred = model.predict(X_test)
                
                # Results
                st.subheader("📈 Model Results")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")
                with col2:
                    st.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
                with col3:
                    st.metric("MAE", f"{np.mean(np.abs(y_test - y_pred)):.2f}")
                
                # Visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Actual vs Predicted")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.scatter(y_test, y_pred, alpha=0.6)
                    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
                    ax.set_xlabel('Actual')
                    ax.set_ylabel('Predicted')
                    ax.set_title('Actual vs Predicted Values')
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("Feature Importance")
                    importance_df = pd.DataFrame({
                        'Feature': features,
                        'Coefficient': model.coef_
                    })
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.barplot(data=importance_df, x='Coefficient', y='Feature', ax=ax)
                    ax.set_title('Feature Coefficients')
                    st.pyplot(fig)
                
                # Prediction tool
                st.subheader("🔮 Make Predictions")
                
                prediction_data = {}
                cols = st.columns(len(features))
                
                for i, feature in enumerate(features):
                    with cols[i]:
                        min_val = float(X[feature].min())
                        max_val = float(X[feature].max())
                        mean_val = float(X[feature].mean())
                        
                        prediction_data[feature] = st.number_input(
                            f"{feature}",
                            min_value=min_val,
                            max_value=max_val,
                            value=mean_val
                        )
                
                if st.button("Predict", type="primary"):
                    input_df = pd.DataFrame([prediction_data])
                    prediction = model.predict(input_df)[0]
                    st.success(f"Predicted {target}: {prediction:.2f}")
            
            else:
                st.warning("Please select features and a different target column.")
        
        else:
            st.error("Dataset needs at least 2 numeric columns for Linear Regression.")
    
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")

else:
    # Sample data demo
    st.subheader("📝 Try with Sample Data")
    
    if st.button("Generate Sample Dataset"):
        # Create sample data
        np.random.seed(42)
        n_samples = 200
        
        data = {
            'house_size': np.random.normal(2000, 500, n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'age': np.random.randint(0, 50, n_samples),
            'garage': np.random.randint(0, 3, n_samples)
        }
        
        # Create realistic price relationship
        data['price'] = (
            data['house_size'] * 100 + 
            data['bedrooms'] * 5000 + 
            data['garage'] * 8000 - 
            data['age'] * 1000 + 
            np.random.normal(0, 10000, n_samples)
        )
        
        sample_df = pd.DataFrame(data)
        
        # Save sample data
        csv = sample_df.to_csv(index=False)
        st.download_button(
            label="Download Sample Data",
            data=csv,
            file_name="sample_house_data.csv",
            mime="text/csv"
        )
        
        st.dataframe(sample_df.head(10))
    
    st.info("👆 Upload a CSV file or generate sample data to get started!")
    
    # Instructions
    st.subheader("📋 Instructions")
    st.markdown("""
    1. **Upload CSV**: Drag and drop your CSV file above
    2. **Select Features**: Choose input columns (X variables)
    3. **Select Target**: Choose the column to predict (y variable)
    4. **Train Model**: Linear Regression model trains automatically
    5. **View Results**: See metrics, plots, and make predictions
    
    **CSV Requirements:**
    - At least 2 numeric columns
    - No missing values in selected columns
    - Reasonable data size (< 10MB recommended)
    """)