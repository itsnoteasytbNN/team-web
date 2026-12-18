import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt


def run_stats(df):
    st.subheader("统计分析结果（A同学负责）")

    # ---------- 描述性统计 ----------
    st.write("### 描述性统计")
    st.dataframe(df.describe())

    # ---------- 独立样本 t 检验 ----------
    st.write("### 独立样本 t 检验")

    col1, col2 = st.columns(2)
    with col1:
        group_col = st.selectbox("选择分组变量（二分类）", df.select_dtypes(include='object').columns, key='t_group')
    with col2:
        value_col = st.selectbox("选择数值变量", df.select_dtypes(include='number').columns, key='t_value')

    if group_col and value_col:
        groups = df[group_col].unique()
        if len(groups) == 2:
            g1 = df[df[group_col] == groups[0]][value_col].dropna()
            g2 = df[df[group_col] == groups[1]][value_col].dropna()

            n1, n2 = len(g1), len(g2)
            m1, m2 = g1.mean(), g2.mean()
            s1, s2 = g1.std(ddof=1), g2.std(ddof=1)

            sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
            t_stat = (m1 - m2) / (sp * np.sqrt(1/n1 + 1/n2))
            dfree = n1 + n2 - 2
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), dfree))
            cohens_d = (m1 - m2) / sp

            st.write(f"**组1（{groups[0]}）**：n={n1}, 均值={m1:.4f}, 标准差={s1:.4f}")
            st.write(f"**组2（{groups[1]}）**：n={n2}, 均值={m2:.4f}, 标准差={s2:.4f}")
            st.write(f"**合并标准差 sp** = {sp:.4f}")
            st.write(f"**t = {t_stat:.4f}, df = {dfree}, p = {p_val:.4f}**")
            st.write(f"**Cohen's d = {cohens_d:.4f}**")

            if p_val < 0.05:
                st.success(f"p < 0.05，两组在 {value_col} 上存在显著差异。")
            else:
                st.info(f"p ≥ 0.05，两组在 {value_col} 上无显著差异。")

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar([str(groups[0]), str(groups[1])], [m1, m2],
                   yerr=[s1/np.sqrt(n1), s2/np.sqrt(n2)], capsize=5, color=['#4C72B0', '#DD8452'])
            ax.set_ylabel(value_col)
            ax.set_title(f"{value_col} 按 {group_col} 分组（均值±标准误）")
            st.pyplot(fig)
        else:
            st.warning(f"分组变量 `{group_col}` 有 {len(groups)} 个水平，t 检验要求恰好 2 组。")

    st.divider()

    # ---------- 卡方独立性检验 ----------
    st.write("### 卡方独立性检验")

    col3, col4 = st.columns(2)
    obj_cols = df.select_dtypes(include='object').columns.tolist()
    with col3:
        chi_row = st.selectbox("选择行变量", obj_cols, key='chi_row')
    with col4:
        chi_col = st.selectbox("选择列变量", obj_cols, key='chi_col')

    if chi_row and chi_col and chi_row != chi_col:
        ct = pd.crosstab(df[chi_row], df[chi_col])
        st.write("**列联表：**")
        st.dataframe(ct)

        chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
        n = ct.values.sum()
        min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
        cramers_v = np.sqrt(chi2 / (n * min_dim))

        st.write("**期望频数：**")
        st.dataframe(pd.DataFrame(expected, index=ct.index, columns=ct.columns))

        st.write(f"**χ² = {chi2:.4f}, df = {dof}, p = {p_chi:.4f}**")
        st.write(f"**Cramér's V = {cramers_v:.4f}**")

        if p_chi < 0.05:
            st.success(f"p < 0.05，`{chi_row}` 与 `{chi_col}` 存在显著关联。")
        else:
            st.info(f"p ≥ 0.05，`{chi_row}` 与 `{chi_col}` 无显著关联。")

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ct.plot(kind='bar', ax=ax2)
        ax2.set_title(f"{chi_row} 与 {chi_col} 的列联表")
        ax2.set_xlabel(chi_row)
        ax2.set_ylabel("频数")
        plt.xticks(rotation=0)
        st.pyplot(fig2)
    elif chi_row == chi_col:
        st.warning("行变量和列变量不能相同。")
