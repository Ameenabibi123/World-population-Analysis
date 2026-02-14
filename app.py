import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import os
warnings.simplefilter(action='ignore', category=FutureWarning)

# Set page config
st.set_page_config(page_title="World Population Analysis", layout="wide")

# Title
st.title("🌍 World Population Analysis Dashboard")
st.markdown("This dashboard provides insights into global population trends, visualizations, and predictive modeling.")

# Load data
@st.cache_data
def load_data():
    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'world_population.csv')
    data = pd.read_csv(csv_path)
    data = data.dropna()
    data.drop(['CCA3', 'Capital'], axis=1, inplace=True)
    return data

data = load_data()

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Visualizations", "Model Prediction"])

if page == "Overview":
    st.header("📊 Overview")

    st.subheader("Dataset Information")
    st.write(f"Number of countries: {len(data)}")
    st.write(f"Number of continents: {data['Continent'].nunique()}")

    st.subheader("Summary Statistics")
    st.dataframe(data.describe())

    st.subheader("Sample Data")
    st.dataframe(data.head())

elif page == "Visualizations":
    st.header("📈 Visualizations")

    # Custom palette
    custom_palette = ['#0b3d91', '#e0f7fa', '#228b22', '#1e90ff', '#8B4513', '#D2691E',
                      '#DAA520', '#556B2F']

    # Number of countries by continent
    st.subheader("Number of Countries by Continent")
    countries_by_continent = data['Continent'].value_counts().reset_index()
    fig1 = px.bar(countries_by_continent, x='Continent', y='count', color='Continent',
                  text='count', color_discrete_sequence=custom_palette)
    fig1.update_layout(xaxis_title='Continents', yaxis_title='Number of Countries')
    st.plotly_chart(fig1, use_container_width=True)

    # World population percentage by continent
    st.subheader("World Population Percentage by Continent")
    continent_population_percentage = data.groupby('Continent')['World Population Percentage'].sum().reset_index()
    fig2 = go.Figure(data=[go.Pie(labels=continent_population_percentage['Continent'],
                                  values=continent_population_percentage['World Population Percentage'])])
    fig2.update_traces(marker=dict(colors=custom_palette, line=dict(color='#FFFFFF', width=1)))
    st.plotly_chart(fig2, use_container_width=True)

    # Population trends by continent
    st.subheader("Population Trends by Continent Over Time")
    df_melted = data.melt(id_vars=['Continent', 'Country/Territory'],
                          value_vars=['2022 Population', '2020 Population', '2015 Population',
                                       '2010 Population', '2000 Population', '1990 Population',
                                       '1980 Population', '1970 Population'],
                          var_name='Year', value_name='Population')
    df_melted['Year'] = df_melted['Year'].str.split().str[0].astype(int)
    population_by_continent = df_melted.groupby(['Continent', 'Year']).sum().reset_index()
    fig3 = px.line(population_by_continent, x='Year', y='Population', color='Continent',
                   color_discrete_sequence=custom_palette)
    fig3.update_layout(xaxis_title='Year', yaxis_title='Population')
    st.plotly_chart(fig3, use_container_width=True)

    # Choropleth maps
    st.subheader("Population Maps")
    col1, col2 = st.columns(2)
    with col1:
        fig4 = px.choropleth(data, locations='Country/Territory', locationmode='country names',
                             color='1970 Population', title='1970 Population')
        st.plotly_chart(fig4, use_container_width=True)
    with col2:
        fig5 = px.choropleth(data, locations='Country/Territory', locationmode='country names',
                             color='2022 Population', title='2022 Population')
        st.plotly_chart(fig5, use_container_width=True)

    # Top populated countries
    st.subheader("Top 8 Most Populated Countries")
    col1, col2 = st.columns(2)
    with col1:
        top_8_1970 = data.groupby('Country/Territory')['1970 Population'].sum().sort_values(ascending=False).head(8)
        fig6 = px.bar(x=top_8_1970.index, y=top_8_1970.values, title='1970')
        st.plotly_chart(fig6, use_container_width=True)
    with col2:
        top_8_2022 = data.groupby('Country/Territory')['2022 Population'].sum().sort_values(ascending=False).head(8)
        fig7 = px.bar(x=top_8_2022.index, y=top_8_2022.values, title='2022')
        st.plotly_chart(fig7, use_container_width=True)

    # Population growth
    st.subheader("Population Growth from 1970 to 2022 (Top 8)")
    growth = (data.groupby('Country/Territory')['2022 Population'].sum() -
              data.groupby('Country/Territory')['1970 Population'].sum()).sort_values(ascending=False).head(8)
    fig8 = px.bar(x=growth.index, y=growth.values, title='Population Growth')
    st.plotly_chart(fig8, use_container_width=True)

    # Land area
    st.subheader("Land Area by Country")
    land_by_country = data.groupby('Country/Territory')['Area (km²)'].sum().sort_values(ascending=False)
    most_land = land_by_country.head(5)
    least_land = land_by_country.tail(5)
    fig9 = make_subplots(rows=1, cols=2, subplot_titles=("Most Land", "Least Land"))
    fig9.add_trace(go.Bar(x=most_land.index, y=most_land.values, marker_color=custom_palette[0]), row=1, col=1)
    fig9.add_trace(go.Bar(x=least_land.index, y=least_land.values, marker_color=custom_palette[1]), row=1, col=2)
    st.plotly_chart(fig9, use_container_width=True)

elif page == "Model Prediction":
    st.header("🤖 Model Prediction")

    st.subheader("Linear Regression Model: Predict 2022 Population from 2020 Population")

    # Train model
    X = data[['2020 Population']]
    y = data['2022 Population']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    st.write(f"Mean Squared Error: {mse:.2f}")
    st.write(f"R² Score: {r2:.2f}")

    # Visualization
    fig = plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Population')
    plt.ylabel('Predicted Population')
    plt.title('Actual vs Predicted Population')
    st.pyplot(fig)

    # Prediction input
    st.subheader("Make a Prediction")
    input_pop = st.number_input("Enter 2020 Population", min_value=0, value=1000000)
    if st.button("Predict 2022 Population"):
        input_scaled = scaler.transform([[input_pop]])
        prediction = model.predict(input_scaled)[0]
        st.write(f"Predicted 2022 Population: {prediction:,.0f}")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit | Data Source: United Nations World Population Prospects")
