import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

# Set page configuration
st.set_page_config(
    page_title="AI-Powered Blog SEO Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

class SEOPerformancePredictor:
    def __init__(self):
        self.df = None
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.features = ['Word_Count', 'Keyword_Density', 'Meta_Description_Length', 
                       'Num_Internal_Links', 'Readability_Score', 'AI_Suggestion_Score',
                       'Avg_Time_On_Page', 'Bounce_Rate', 'Image_Count', 
                       'Content_Update_Frequency', 'Backlink_Count', 'Title_Length',
                       'URL_Depth', 'Use_Structured_Data']
        
    def load_data(self, data):
        """Load and preprocess the dataset"""
        self.df = data.copy()
        
        # Ensure SEO_Performance_Class is categorical
        if 'SEO_Performance_Class' in self.df.columns:
            self.df['SEO_Performance_Class'] = self.df['SEO_Performance_Class'].astype('category')
        
        return self.df
    
    def prepare_features(self):
        """Prepare features for model training"""
        available_features = [f for f in self.features if f in self.df.columns]
        X = self.df[available_features]
        y = self.df['SEO_Performance_Class']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        return X, y
    
    def train_model(self, model_type='Random Forest'):
        """Train the selected model"""
        if model_type == 'Random Forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'Logistic Regression':
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == 'SVM':
            self.model = SVC(random_state=42, probability=True)
        
        self.model.fit(self.X_train, self.y_train)
        
        # Calculate accuracy
        y_pred = self.model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, y_pred)
        
        return accuracy, classification_report(self.y_test, y_pred)
    
    def predict_performance(self, features):
        """Predict SEO performance for given features"""
        if self.model:
            return self.model.predict(features)[0], self.model.predict_proba(features)[0]
        return None, None

def main():
    # Initialize the predictor
    predictor = SEOPerformancePredictor()
    
    # Main header
    st.markdown('<div class="main-header">🤖 AI-Powered Blog SEO Performance Predictor</div>', 
               unsafe_allow_html=True)
    
    # Sidebar for navigation and controls
    st.sidebar.title("Navigation & Controls")
    
    # File upload
    st.sidebar.subheader("📁 Upload Dataset")
    uploaded_file = st.sidebar.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        # Load data
        df = pd.read_csv(uploaded_file)
        predictor.load_data(df)
        
        # Model selection
        st.sidebar.subheader("🤖 Machine Learning Model")
        model_type = st.sidebar.selectbox(
            "Select Model",
            ["Random Forest", "Logistic Regression", "SVM"]
        )
        
        # Filters
        st.sidebar.subheader("🔍 Data Filters")
        
        # Word Count filter
        word_count_range = st.sidebar.slider(
            "Word Count Range",
            min_value=int(df['Word_Count'].min()),
            max_value=int(df['Word_Count'].max()),
            value=(int(df['Word_Count'].min()), int(df['Word_Count'].max()))
        )
        
        # Readability Score filter
        readability_range = st.sidebar.slider(
            "Readability Score Range",
            min_value=float(df['Readability_Score'].min()),
            max_value=float(df['Readability_Score'].max()),
            value=(float(df['Readability_Score'].min()), float(df['Readability_Score'].max()))
        )
        
        # Average Time on Page filter
        time_on_page_range = st.sidebar.slider(
            "Avg. Time on Page (sec)",
            min_value=float(df['Avg_Time_On_Page'].min()),
            max_value=float(df['Avg_Time_On_Page'].max()),
            value=(float(df['Avg_Time_On_Page'].min()), float(df['Avg_Time_On_Page'].max()))
        )
        
        # Apply filters
        filtered_df = df[
            (df['Word_Count'] >= word_count_range[0]) & 
            (df['Word_Count'] <= word_count_range[1]) &
            (df['Readability_Score'] >= readability_range[0]) & 
            (df['Readability_Score'] <= readability_range[1]) &
            (df['Avg_Time_On_Page'] >= time_on_page_range[0]) & 
            (df['Avg_Time_On_Page'] <= time_on_page_range[1])
        ]
        
        # Main content area
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Overview", "🔍 Performance Analysis", "📈 Key Drivers", 
            "🤖 AI Insights", "📥 Export Results"
        ])
        
        with tab1:
            st.markdown('<div class="section-header">Dataset Overview & Performance Distribution</div>', 
                       unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Blog Posts", len(filtered_df))
            with col2:
                st.metric("Features Available", len(predictor.features))
            with col3:
                class_dist = filtered_df['SEO_Performance_Class'].value_counts()
                st.metric("Most Common Class", class_dist.index[0])
            
            # Performance distribution pie chart
            st.subheader("📈 Predicted SEO Classes Distribution")
            
            fig_pie = px.pie(
                filtered_df, 
                names='SEO_Performance_Class',
                title='Distribution of SEO Performance Classes',
                color='SEO_Performance_Class',
                color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
            st.info("""
            **What This Chart Tells You:**
            - Shows the proportion of blog posts in each SEO performance category
            - Helps understand the overall performance distribution of your content
            - Identifies opportunities for improvement in underperforming categories
            """)
        
        with tab2:
            st.markdown('<div class="section-header">SEO Performance Drivers Analysis</div>', 
                       unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Keyword Density vs SEO Performance
                st.subheader("🔤 Keyword Density vs SEO Performance")
                fig_kw = px.box(
                    filtered_df, 
                    x='SEO_Performance_Class', 
                    y='Keyword_Density',
                    color='SEO_Performance_Class',
                    color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
                )
                st.plotly_chart(fig_kw, use_container_width=True)
                
                st.info("""
                **Insight:** Posts with keyword density around 1.5-2.0% tend to perform better. 
                Very low or very high densities may correlate with lower performance.
                """)
            
            with col2:
                # Backlinks vs SEO Performance
                st.subheader("🔗 Backlink Count vs SEO Performance")
                fig_bl = px.box(
                    filtered_df, 
                    x='SEO_Performance_Class', 
                    y='Backlink_Count',
                    color='SEO_Performance_Class',
                    color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
                )
                st.plotly_chart(fig_bl, use_container_width=True)
                
                st.info("""
                **Insight:** Posts with higher backlink counts are strongly correlated 
                with better SEO performance. Focus on building quality backlinks.
                """)
        
        with tab3:
            st.markdown('<div class="section-header">Content Engagement Analysis</div>', 
                       unsafe_allow_html=True)
            
            # Readability vs Time on Page
            st.subheader("📖 Readability vs Engagement Time")
            fig_scatter = px.scatter(
                filtered_df,
                x='Readability_Score',
                y='Avg_Time_On_Page',
                color='SEO_Performance_Class',
                size='Word_Count',
                hover_data=['Title'],
                color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'},
                title='Readability Score vs Average Time on Page'
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
            st.info("""
            **Key Insights:**
            - Higher readability scores correlate with longer average time on page
            - High-performing SEO posts (blue) cluster around high readability and engagement
            - Low-performing posts (red) often have poor readability or low engagement
            - **Action:** Prioritize writing clarity and user-friendly content
            """)
            
            # Additional metrics analysis
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Social Engagement vs Performance")
                fig_social = px.violin(
                    filtered_df,
                    x='SEO_Performance_Class',
                    y='Bounce_Rate',
                    color='SEO_Performance_Class',
                    color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
                )
                st.plotly_chart(fig_social, use_container_width=True)
                
            with col2:
                st.subheader("🖼️ Image Count Impact")
                fig_images = px.box(
                    filtered_df,
                    x='SEO_Performance_Class',
                    y='Image_Count',
                    color='SEO_Performance_Class',
                    color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
                )
                st.plotly_chart(fig_images, use_container_width=True)
        
        with tab4:
            st.markdown('<div class="section-header">AI Model Insights & Predictions</div>', 
                       unsafe_allow_html=True)
            
            # Train model and show results
            if st.button("🚀 Train AI Model & Generate Insights"):
                with st.spinner("Training AI model and generating insights..."):
                    # Prepare features and train model
                    X, y = predictor.prepare_features()
                    accuracy, report = predictor.train_model(model_type)
                    
                    # Display model performance
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Model Accuracy", f"{accuracy:.2%}")
                        st.metric("Model Type", model_type)
                    
                    with col2:
                        st.metric("Training Samples", len(predictor.X_train))
                        st.metric("Test Samples", len(predictor.X_test))
                    
                    # Feature importance
                    if hasattr(predictor.model, 'feature_importances_'):
                        st.subheader("🎯 Feature Importance")
                        feature_importance = pd.DataFrame({
                            'feature': predictor.features,
                            'importance': predictor.model.feature_importances_
                        }).sort_values('importance', ascending=True)
                        
                        fig_importance = px.bar(
                            feature_importance,
                            x='importance',
                            y='feature',
                            orientation='h',
                            title='Feature Importance for SEO Performance Prediction'
                        )
                        st.plotly_chart(fig_importance, use_container_width=True)
                    
                    # Performance by different segments
                    st.subheader("📋 Performance Analysis by Segment")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        # By word count segments
                        filtered_df['Word_Count_Group'] = pd.cut(
                            filtered_df['Word_Count'], 
                            bins=3, 
                            labels=['Short', 'Medium', 'Long']
                        )
                        word_count_perf = filtered_df.groupby('Word_Count_Group')['SEO_Performance_Class'].value_counts(normalize=True).unstack()
                        st.write("**Performance by Content Length:**")
                        st.dataframe(word_count_perf.style.format("{:.2%}"))
                    
                    with col2:
                        # By readability segments
                        filtered_df['Readability_Group'] = pd.cut(
                            filtered_df['Readability_Score'], 
                            bins=3, 
                            labels=['Hard', 'Moderate', 'Easy']
                        )
                        readability_perf = filtered_df.groupby('Readability_Group')['SEO_Performance_Class'].value_counts(normalize=True).unstack()
                        st.write("**Performance by Readability:**")
                        st.dataframe(readability_perf.style.format("{:.2%}"))
                    
                    with col3:
                        # By backlink segments
                        filtered_df['Backlink_Group'] = pd.cut(
                            filtered_df['Backlink_Count'], 
                            bins=3, 
                            labels=['Low', 'Medium', 'High']
                        )
                        backlink_perf = filtered_df.groupby('Backlink_Group')['SEO_Performance_Class'].value_counts(normalize=True).unstack()
                        st.write("**Performance by Backlinks:**")
                        st.dataframe(backlink_perf.style.format("{:.2%}"))
        
        with tab5:
            st.markdown('<div class="section-header">Export Results & Recommendations</div>', 
                       unsafe_allow_html=True)
            
            # Final insights summary
            st.subheader("📋 Final Insight Summary")
            
            performance_summary = filtered_df['SEO_Performance_Class'].value_counts(normalize=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("High Performance", f"{performance_summary.get('High', 0):.2%}")
            with col2:
                st.metric("Medium Performance", f"{performance_summary.get('Medium', 0):.2%}")
            with col3:
                st.metric("Low Performance", f"{performance_summary.get('Low', 0):.2%}")
            
            # Key recommendations
            st.subheader("🎯 Key Recommendations")
            
            recommendations = """
            1. **For Low Performing Content:**
               - Conduct comprehensive content audits
               - Improve keyword optimization (target 1.5-2.0% density)
               - Enhance readability scores
               - Build quality backlinks
            
            2. **For Medium Performing Content:**
               - Optimize meta descriptions and title tags
               - Increase internal linking
               - Add more visual content (images/videos)
               - Improve user engagement metrics
            
            3. **For High Performing Content:**
               - Replicate successful patterns
               - Update and refresh content regularly
               - Promote through social channels
               - Build more authoritative backlinks
            """
            
            st.info(recommendations)
            
            # Download results
            st.subheader("📥 Download Prediction Results")
            
            # Add predictions to dataframe if model is trained
            if predictor.model:
                X_full = filtered_df[predictor.features]
                filtered_df['AI_Prediction'] = predictor.model.predict(X_full)
                filtered_df['Prediction_Confidence'] = np.max(predictor.model.predict_proba(X_full), axis=1)
            
            # Convert dataframe to CSV for download
            csv = filtered_df.to_csv(index=False)
            
            st.download_button(
                label="📄 Download Full Results (CSV)",
                data=csv,
                file_name="seo_performance_predictions.csv",
                mime="text/csv"
            )
            
            # Show sample of the data to download
            st.subheader("📊 Data Preview")
            st.dataframe(filtered_df.head(10))
    
    else:
        # Welcome screen when no file is uploaded
        st.markdown("""
        ## 🚀 Welcome to the AI-Powered SEO Performance Predictor!
        
        This tool helps you predict and analyze blog SEO performance using machine learning.
        
        ### 📋 How to get started:
        
        1. **Upload your dataset** using the file uploader in the sidebar
        2. **Select your preferred ML model** (Random Forest, Logistic Regression, or SVM)
        3. **Apply filters** to focus on specific content segments
        4. **Explore insights** through interactive visualizations
        5. **Download results** for further analysis
        
        ### 🎯 What you'll discover:
        
        - SEO performance distribution across your content
        - Key factors driving SEO success
        - Content optimization opportunities
        - AI-powered predictions and recommendations
        
        ### 📊 Sample Dataset Structure:
        
        The tool expects a CSV file with columns like:
        - Blog metrics: Word_Count, Readability_Score, Backlink_Count, etc.
        - Engagement metrics: Avg_Time_On_Page, Bounce_Rate, etc.
        - Target variable: SEO_Performance_Class (High/Medium/Low)
        
        **Ready to begin? Upload your dataset in the sidebar!**
        """)
        
        # Add sample data creation option for testing
        if st.button("🧪 Load Sample Data for Demo"):
            sample_data = create_sample_data()
            predictor.load_data(sample_data)
            st.success("Sample data loaded! You can now explore the dashboard features.")
            st.dataframe(sample_data.head())

def create_sample_data():
    """Create sample data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'Title': [f'Blog Post {i+1}' for i in range(n_samples)],
        'Word_Count': np.random.randint(500, 3000, n_samples),
        'Keyword_Density': np.random.uniform(0.5, 3.5, n_samples),
        'Meta_Description_Length': np.random.randint(100, 320, n_samples),
        'Num_Internal_Links': np.random.randint(0, 20, n_samples),
        'Readability_Score': np.random.uniform(20, 100, n_samples),
        'AI_Suggestion_Score': np.random.uniform(0, 1, n_samples),
        'Avg_Time_On_Page': np.random.uniform(10, 600, n_samples),
        'Bounce_Rate': np.random.uniform(20, 90, n_samples),
        'Image_Count': np.random.randint(0, 10, n_samples),
        'Content_Update_Frequency': np.random.randint(0, 12, n_samples),
        'Backlink_Count': np.random.randint(0, 100, n_samples),
        'Title_Length': np.random.randint(30, 90, n_samples),
        'URL_Depth': np.random.randint(1, 6, n_samples),
        'Use_Structured_Data': np.random.randint(0, 2, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable based on features (simplified logic)
    performance_score = (
        df['Backlink_Count'] * 0.3 +
        df['Readability_Score'] * 0.2 +
        df['Avg_Time_On_Page'] * 0.15 +
        df['Keyword_Density'] * 0.1 +
        df['Word_Count'] * 0.05 +
        df['Image_Count'] * 0.05 +
        np.random.normal(0, 0.2, n_samples)
    )
    
    # Convert to categories
    df['SEO_Performance_Class'] = pd.cut(
        performance_score,
        bins=3,
        labels=['Low', 'Medium', 'High']
    )
    
    return df

if __name__ == "__main__":
    main()