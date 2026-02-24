# ==========================================
# 随机森林回归完整教学代码（预测房价）
# ==========================================

# 1. 导入必要库
import numpy as np
import pandas as pd

# 数据集
from sklearn.datasets import fetch_california_housing

# 数据划分
from sklearn.model_selection import train_test_split, GridSearchCV

# 随机森林回归模型
from sklearn.ensemble import RandomForestRegressor

# 评价指标
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------------------
# 2. 加载数据
# ------------------------------------------

data = fetch_california_housing()

X = data.data      # 特征矩阵
y = data.target    # 目标值（房价）

feature_names = data.feature_names

print("特征名称：", feature_names)
print("样本数量：", X.shape[0])
print("特征数量：", X.shape[1])

# ------------------------------------------
# 3. 划分训练集和测试集
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("训练集大小：", X_train.shape)
print("测试集大小：", X_test.shape)

# ------------------------------------------
# 4. 创建基础随机森林模型
# ------------------------------------------

rf = RandomForestRegressor(
    random_state=42
)

# ------------------------------------------
# 5. 先训练一个基础模型（不调参）
# ------------------------------------------

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("\n===== 基础模型结果 =====")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))


# ==========================================
# 6. 开始调参（重点学习部分）
# ==========================================

"""
随机森林关键调参参数解释：

n_estimators      -> 树的数量（最重要）
max_depth         -> 树的最大深度（控制过拟合）
min_samples_split -> 内部节点最小分裂样本数
min_samples_leaf  -> 叶子节点最小样本数
max_features      -> 每次分裂使用的特征数量
"""

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', None]
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='r2',     # 回归用 r2
    n_jobs=-1,
    verbose=1
)

print("\n开始网格搜索调参...")
grid_search.fit(X_train, y_train)

# ------------------------------------------
# 7. 输出最佳参数
# ------------------------------------------

print("\n最佳参数组合：")
print(grid_search.best_params_)

print("最佳交叉验证R2：", grid_search.best_score_)

# ------------------------------------------
# 8. 使用最佳模型预测
# ------------------------------------------

best_model = grid_search.best_estimator_

y_pred_best = best_model.predict(X_test)

print("\n===== 调参后模型结果 =====")
print("MSE:", mean_squared_error(y_test, y_pred_best))
print("R2:", r2_score(y_test, y_pred_best))


# ------------------------------------------
# 9. 查看特征重要性
# ------------------------------------------

importances = best_model.feature_importances_

indices = np.argsort(importances)[::-1]

print("\n特征重要性排名：")
for i in range(len(feature_names)):
    print(f"{feature_names[indices[i]]} : {importances[indices[i]]:.4f}")