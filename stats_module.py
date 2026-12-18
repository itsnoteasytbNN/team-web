import streamlit as st

def run_stats(df):
    st.subheader("统计分析结果（A同学负责）")
    st.write(df.describe())
