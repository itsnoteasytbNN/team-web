import streamlit as st
import pandas as pd

from stats_module import run_stats
from reg_module import run_regression
from ml_module import run_ml

st.set_page_config(page_title="团队数据分析平台", layout="wide")
st.title("📊 团队数据分析平台")

uploaded_file = st.file_uploader("请上传 CSV 文件", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="gbk")

    tab1, tab2, tab3, tab4 = st.tabs(["数据预览", "统计分析(A)", "回归分析(B)", "机器学习(C)"])

    with tab1:
        st.subheader("前 5 行数据预览")
        st.dataframe(df.head(5))

    with tab2:
        run_stats(df)

    with tab3:
        run_regression(df)

    with tab4:
        run_ml(df)
