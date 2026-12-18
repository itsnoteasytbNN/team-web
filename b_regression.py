# -*- coding: utf-8 -*-
"""
B · 回归工程师提交文件
功能 3：解释性回归   功能 4：预测性回归

团队接口约定（D 按此对接）：
    run_explanatory_regression(df, target, features) -> (表格 DataFrame, 图 Figure)
    run_predictive_regression(df, target, features, date_col, split_col)
        -> (表格 DataFrame, 图 Figure, 切分说明 str)

队友 4 条要求的落实：
  1. 函数第一个参数接收 df（上传表格读出的 DataFrame）。OK
  2. 结果展示（st.write / st.dataframe / st.pyplot）写在函数内部。OK
     D 只需 `with tab3: run_explanatory_regression(uploaded_df)` 即可，
     不必再手动展示。返回值仅用于存档 / 命令行自测。
  3. 模块里不写 st.set_page_config(...)，避免与主程序冲突。OK
  4. 额外库见 requirements_b.txt，请 D 合并进总 requirements.txt。

依赖：pandas numpy matplotlib statsmodels scikit-learn streamlit
自测：python b_regression.py Hotel_Model_Features.csv
      （render=False，不触发网页展示，仅产出表与图用于人工核对公式）
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import statsmodels.api as sm
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def setup_chinese_font():
    """不加这句，图上的中文会变成方框。"""
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian",
                  "Noto Sans CJK SC", "Source Han Sans SC",
                  "WenQuanYi Micro Hei", "PingFang SC", "Arial Unicode MS"]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_chinese_font()

# 换数据集时只改这里：目标列与特征列
TARGET = "occupied_rooms"
EXPLAN_FEATURES = [
    "rooms_on_books_previous_evening",
    "is_holiday", "is_event_day",
    "weekday_1", "weekday_2", "weekday_3",
    "weekday_4", "weekday_5", "weekday_6",
    "month_sin", "month_cos",
]
PRED_FEATURES = [
    "lag_1", "lag_7", "mean_previous_7",
    "rooms_on_books_previous_evening",
    "is_holiday", "is_event_day",
    "weekday_1", "weekday_2", "weekday_3",
    "weekday_4", "weekday_5", "weekday_6",
    "month_sin", "month_cos",
]


def _check_columns(df, target, features):
    """缺列时给出友好提示，网页报错不吓人。"""
    missing = [c for c in [target] + features if c not in df.columns]
    if missing:
        raise ValueError(
            f"数据里缺少这些列：{missing}\n实际列名：{list(df.columns)}"
        )


# ============================================================
# 功能 3：解释性回归 -> (表格, 图)
# 回答"是什么在影响入住间夜"：看系数方向、大小与 p 值
# ============================================================
def run_explanatory_regression(
    df, target=TARGET, features=EXPLAN_FEATURES, render=True
):
    _check_columns(df, target, features)
    sub = df[[target] + features].apply(pd.to_numeric, errors="coerce").dropna()

    y = sub[target]
    X = sm.add_constant(sub[features])
    model = sm.OLS(y, X).fit()

    table = pd.DataFrame({
        "系数": model.params,
        "标准误": model.bse,
        "p值": model.pvalues,
    })
    table.loc["R²（模型整体）"] = [model.rsquared, np.nan, np.nan]

    coef = model.params.drop("const")
    coef = coef.reindex(coef.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coef.index, coef.values)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_title("各因素对入住间夜的影响方向与大小")
    ax.set_xlabel("系数（正=推高入住，负=拉低入住）")
    fig.tight_layout()

    # 结果展示写在函数内部（队友第 2 条要求）
    if render:
        st.write("**系数表**：正系数推高入住，负系数拉低；p<0.05 才算显著。")
        st.dataframe(table.round(4))
        st.pyplot(fig)
    return table, fig


# ============================================================
# 功能 4：预测性回归 -> (表格, 图, 切分说明)
# 回答"预测得准不准"；关键：按时间切分，绝不随机打乱
# ============================================================
def run_predictive_regression(
    df, target=TARGET, features=PRED_FEATURES,
    date_col="date", split_col="split", render=True
):
    _check_columns(df, target, features)
    cols = [c for c in [date_col, split_col, target] + features if c in df.columns]
    work = df[cols].copy()
    for c in [target] + features:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=[target] + features)

    if split_col in work.columns and set(work[split_col].dropna().unique()) >= {"train", "test"}:
        train = work[work[split_col] == "train"]
        test = work[work[split_col] == "test"]
        split_desc = f"数据自带 split 列 → 训练 {len(train)} 行 / 测试 {len(test)} 行"
    elif date_col in work.columns:
        work = work.sort_values(date_col).reset_index(drop=True)
        cut = int(len(work) * 0.8)
        train, test = work.iloc[:cut], work.iloc[cut:]
        split_desc = f"按日期排序 80/20 → 训练 {len(train)} 行 / 测试 {len(test)} 行"
    else:
        cut = int(len(work) * 0.8)
        train, test = work.iloc[:cut], work.iloc[cut:]
        split_desc = f"按数据行序 80/20 → 训练 {len(train)} 行 / 测试 {len(test)} 行"

    model = LinearRegression().fit(train[features], train[target])
    pred = model.predict(test[features])

    mae = mean_absolute_error(test[target], pred)
    rmse = np.sqrt(mean_squared_error(test[target], pred))
    table = pd.DataFrame({"指标": ["MAE", "RMSE"], "数值": [mae, rmse]})

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(test[target], pred, alpha=0.7)
    lo, hi = min(test[target].min(), pred.min()), max(test[target].max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", label="完美预测线")
    ax.set_xlabel("真实入住间夜")
    ax.set_ylabel("预测入住间夜")
    ax.set_title("预测对比散点图（测试集）")
    ax.legend()
    fig.tight_layout()

    # 结果展示写在函数内部（队友第 2 条要求）
    if render:
        st.caption(f"切分方式：{split_desc}")
        st.dataframe(table.round(4))
        st.pyplot(fig)
    return table, fig, split_desc


def main():
    """自测：一键复现讲稿里的表与图，便于人工核对公式。"""
    path = sys.argv[1] if len(sys.argv) > 1 else "Hotel_Model_Features.csv"
    df = pd.read_csv(path)
    print(f"读取数据：{path}  ({len(df)} 行, {len(df.columns)} 列)\n")

    table3, fig3 = run_explanatory_regression(df, render=False)
    print("=== 功能 3 · 解释性回归 ===")
    print(table3.round(4).to_string())
    fig3.savefig("coefficients.png", dpi=150)
    table3.to_csv("explanatory_regression.csv", encoding="utf-8-sig")

    table4, fig4, split_desc = run_predictive_regression(df, render=False)
    print("\n=== 功能 4 · 预测性回归 ===")
    print(split_desc)
    print(table4.round(4).to_string())
    fig4.savefig("prediction_scatter.png", dpi=150)
    table4.to_csv("predictive_regression_metrics.csv", index=False, encoding="utf-8-sig")

    print("\n已产出：explanatory_regression.csv、predictive_regression_metrics.csv、"
          "coefficients.png、prediction_scatter.png")


if __name__ == "__main__":
    main()
