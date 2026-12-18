import streamlit as st
import pandas as pd

# 设置网页标题
st.set_page_config(page_title="团队数据平台", layout="wide")
st.title("📊 团队数据分析平台")

# 上传 CSV 文件的按钮
uploaded_file = st.file_uploader("请上传 CSV 文件", type=["csv"])

if uploaded_file is not None:
    # 自动尝试两种常见编码读取，防止中文乱码报错
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="gbk")

    st.success(f"上传成功！共 {df.shape[0]} 行，{df.shape[1]} 列")
    st.subheader("前 5 行数据预览")
    st.dataframe(df.head(5))