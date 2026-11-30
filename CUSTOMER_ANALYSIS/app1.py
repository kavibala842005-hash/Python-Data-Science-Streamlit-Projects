
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Customer Analytics",
    page_icon="📊",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F6FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #172554;
    font-weight: 800;
}

h2, h3 {
    color: #263B73;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #FFFFFF, #E8EAFE);
    padding: 20px;
    border-radius: 15px;
    border-left: 5px solid #6366F1;
    box-shadow: 0px 3px 12px rgba(0,0,0,0.07);
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATASET ----------------

df = pd.read_csv("income.csv.xls")



# ---------------- HEADER ----------------

st.markdown("""
<div style="
background: linear-gradient(120deg, #172554, #4F46E5, #9333EA);
padding: 30px;
border-radius: 18px;
margin-bottom: 25px;
">
<h1 style="color:white; margin:0;">
Customer Income & Spending Analysis
</h1>
<p style="color:#E0E7FF; font-size:17px;">
Business Intelligence Dashboard | Customer Insights
</p>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 Dashboard Menu")



st.sidebar.subheader("Customer Filters")

gender_options = st.sidebar.multiselect(
    "Select Gender",
    options=df["Gender"].unique(),
    default=df["Gender"].unique()
)

age_min = int(df["Age"].min())
age_max = int(df["Age"].max())

age_range = st.sidebar.slider(
    "Select Age Range",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max)
)


st.sidebar.info(
    "Customer Analytics Dashboard\n\n"
    "Explore customer income and spending behaviour."
)


# ---------------- FILTER DATA ----------------

filtered_df = df[
    (df["Gender"].isin(gender_options)) &
    (df["Age"].between(age_range[0], age_range[1]))
]


# ---------------- KPI CARDS ----------------

st.header("📌 Customer Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Customers",
        len(filtered_df)
    )

with col2:
    st.metric(
        "Average Age",
        round(filtered_df["Age"].mean(), 1)
        if not filtered_df.empty else 0
    )

with col3:
    st.metric(
        "Average Income",
        f"${filtered_df['Annual Income (k$)'].mean():.1f}k"
        if not filtered_df.empty else "$0"
    )

with col4:
    st.metric(
        "Average Spending",
        round(filtered_df["Spending Score"].mean(), 1)
        if not filtered_df.empty else 0
    )


st.divider()


if filtered_df.empty:

    st.warning("No customers found for the selected filters.")

else:

    # ---------------- TABS ----------------

    tab1, tab2, tab3 = st.tabs([
        "📊 Analytics",
        "👥 Customer Data",
        "📈 Data Summary"
    ])

    with tab1:

        st.header("Customer Analytics")

        # AGE DISTRIBUTION

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Age Distribution")

            fig, ax = plt.subplots(figsize=(4, 3))

            sns.histplot(
                data=filtered_df,
                x="Age",
                bins=15,
                kde=True,
                color="#6366F1",
                ax=ax
            )

            ax.set_xlabel("Customer Age")
            ax.set_ylabel("Number of Customers")
            ax.set_title("Age Distribution")

            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)


        # GENDER DISTRIBUTION

        with col2:

            st.subheader("Gender Distribution")

            gender_count = filtered_df["Gender"].value_counts()

            fig, ax = plt.subplots(figsize=(3, 2))

            ax.pie(
                gender_count,
                labels=gender_count.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=["#6366F1", "#F472B6"],
                wedgeprops={"width": 0.45}
            )

            ax.set_title("Customer Gender Distribution")

            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)


        st.divider()

        # INCOME VS SPENDING

        st.subheader("Income vs Spending Behaviour")

        fig, ax = plt.subplots(figsize=(3, 2))

        sns.scatterplot(
            data=filtered_df,
            x="Annual Income (k$)",
            y="Spending Score",
            hue="Gender",
            palette="Set1",
            s=90,
            ax=ax
        )

        ax.set_title("Annual Income vs Spending Score")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)


        # INCOME DISTRIBUTION

        st.subheader("Annual Income Distribution")

        fig, ax = plt.subplots(figsize=(3, 2))

        sns.histplot(
            data=filtered_df,
            x="Annual Income (k$)",
            bins=15,
            color="#06B6D4",
            kde=True,
            ax=ax
        )

        ax.set_title("Customer Annual Income")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)


    # ---------------- CUSTOMER DATA ----------------

    with tab2:

        st.header("Customer Information")

        st.write(
            "Explore the customer records using the selected filters."
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.write("Total Records:", len(filtered_df))

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Customer Data",
            data=csv_data,
            file_name="customer_data.csv",
            mime="text/csv"
        )


    # ---------------- DATA SUMMARY ----------------

    with tab3:

        st.header("Statistical Data Summary")

        st.dataframe(
            filtered_df.describe(),
            use_container_width=True
        )

        st.subheader("Missing Values")

        missing_values = filtered_df.isnull().sum()

        st.dataframe(
            missing_values.rename("Missing Count"),
            use_container_width=True
        )


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#64748B; padding:15px;">
Customer Income & Spending Analysis Dashboard<br>
Built with Python, Pandas, Matplotlib, Seaborn and Streamlit
</div>
""", unsafe_allow_html=True)
