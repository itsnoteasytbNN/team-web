# B · 回归分析模块

酒店经营数据分析平台（Hospitality Analytics Lab）中由 B 负责的两个功能：

- **功能 3 · 解释性回归** — 回答"是什么在影响入住间夜"，输出系数、标准误、p 值、R² 与系数图
- **功能 4 · 预测性回归** — 回答"预测得准不准"，输出 MAE / RMSE、预测对比散点图；按时间切分训练集与测试集

本模块只包含 B 的两个函数，不含网站主程序，由 D 集成进统一网页。

## 文件说明

| 文件 | 作用 |
|---|---|
| `b_regression.py` | 两个函数 `run_explanatory_regression`、`run_predictive_regression` |
| `requirements.txt` | 本模块依赖的 Python 库（请 D 合并进主仓库的同名文件） |

## 团队接口约定

函数第一个参数接收上传表格读出的 `DataFrame`：

```python
run_explanatory_regression(df, target, features) -> (表格 DataFrame, 图 Figure)
run_predictive_regression(df, target, features, date_col, split_col)
    -> (表格 DataFrame, 图 Figure, 切分说明 str)
```

结果展示（`st.write` / `st.dataframe` / `st.pyplot`）已写在函数内部。D 对接时只需：

```python
import streamlit as st
from b_regression import run_explanatory_regression, run_predictive_regression

with tab3:
    run_explanatory_regression(uploaded_df)
with tab4:
    run_predictive_regression(uploaded_df)
```

无需再手动展示。模块内不写 `st.set_page_config(...)`，避免与主程序冲突。

## 环境与依赖

```bash
pip install -r requirements.txt
```

依赖：`streamlit`、`pandas`、`numpy`、`matplotlib`、`statsmodels`、`scikit-learn`。

## 自测（人工核对公式）

把数据文件放到本目录，运行：

```bash
python b_regression.py Hotel_Model_Features.csv
```

自测使用 `render=False`，不触发网页展示，只产出 4 个文件用于核对计算结果：

| 产出文件 | 内容 |
|---|---|
| `explanatory_regression.csv` | 系数表（系数、标准误、p 值、R²） |
| `predictive_regression_metrics.csv` | 误差指标（MAE、RMSE） |
| `coefficients.png` | 系数图 |
| `prediction_scatter.png` | 预测对比散点图（含完美预测线） |

核对要点：

- 程序输出 `p=0.0000` 应念作 `p<0.001`（四舍五入显示），不要念"p 等于零"
- 时间序列必须按日期先后切分（前 80% 训练、后 20% 测试），不能随机打乱
- 换数据集时，只改文件顶部的 `TARGET` / `EXPLAN_FEATURES` / `PRED_FEATURES` 常量
