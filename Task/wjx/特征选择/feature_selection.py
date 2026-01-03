import pandas as pd
import numpy as np
import os

print('工作目录:', os.getcwd())
# 读取模型输入数据
df = pd.read_csv('data_for_modeling.csv', encoding='utf-8-sig')
print('原始shape:', df.shape)

# 确认目标列
target = '抑郁'
if target not in df.columns:
    raise ValueError("目标列 '抑郁' 不存在，请检查 data_for_modeling.csv")

# 选择数值特征（排除问卷编号和目标）
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c not in ['抑郁']]
if '问卷编号' in numeric_cols:
    numeric_cols.remove('问卷编号')
print('数值特征数量:', len(numeric_cols))

# 1) 计算特征与目标的皮尔逊相关系数（绝对值）
corr_with_target = df[numeric_cols].corrwith(df[target]).abs().sort_values(ascending=False)
# 保存相关性表
corr_with_target.to_csv('feature_correlations_with_target.csv', header=['abs_corr_with_target'])
print('已保存 feature_correlations_with_target.csv')

# 设定相关性阈值并删除低相关性特征
corr_threshold = 0.1
corr_selected = corr_with_target[corr_with_target >= corr_threshold].index.tolist()
print(f"按阈值 {corr_threshold} 筛选后特征数: {len(corr_selected)}")

# 2) 计算 VIF（对相关性筛选后的特征）
# 使用 statsmodels 的 variance_inflation_factor
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
except Exception as e:
    raise ImportError('缺少 statsmodels，请安装：pip install statsmodels')

X_vif = df[corr_selected].fillna(df[corr_selected].median())

# 迭代移除 VIF > threshold 的特征（阈值设为10）
vif_threshold = 10.0

def compute_vif(df_X):
    X = df_X.values
    vifs = []
    for i in range(X.shape[1]):
        try:
            v = variance_inflation_factor(X, i)
        except Exception:
            v = np.nan
        vifs.append(v)
    return pd.Series(vifs, index=df_X.columns)

vif_series = compute_vif(X_vif)

removed = []
while True:
    if vif_series.empty:
        break
    max_vif = vif_series.max()
    if pd.isna(max_vif):
        break
    if max_vif <= vif_threshold:
        break
    drop_feature = vif_series.idxmax()
    removed.append((drop_feature, float(max_vif)))
    X_vif = X_vif.drop(columns=[drop_feature])
    vif_series = compute_vif(X_vif)

print('迭代移除高 VIF 特征完成，移除数:', len(removed))
if removed:
    pd.DataFrame(removed, columns=['feature','vif']).to_csv('vif_removed_log.csv', index=False)
    print('已保存 vif_removed_log.csv')

# 最终保留特征
vif_selected = X_vif.columns.tolist()
print('VIF 筛选后保留特征数:', len(vif_selected))

# 保存特征选择结果（含相关性和最终 VIF）
res = pd.DataFrame(index=corr_with_target.index)
res['abs_corr_with_target'] = corr_with_target
res['corr_selected'] = res['abs_corr_with_target'] >= corr_threshold
# 添加 VIF（只有被计算过的特征）
res['vif'] = np.nan
# 计算一次入选特征的 VIF（基于原始 corr_selected 集合）
if len(corr_selected) > 0:
    vif_init = compute_vif(df[corr_selected].fillna(df[corr_selected].median()))
    for c in vif_init.index:
        res.loc[c, 'vif'] = float(vif_init.get(c, np.nan))
# 标记最终是否被选中
res['selected'] = res.index.isin(vif_selected)
res.to_csv('features_selected.csv')
print("已保存 features_selected.csv（包括相关性、VIF 和是否最终选中）")

# 同时保存最终特征子集数据（含问卷编号如存在和目标）
final_cols = [c for c in vif_selected if c in df.columns]
if '问卷编号' in df.columns:
    final_cols = ['问卷编号'] + final_cols
final_cols = final_cols + [target]
final_df = df[final_cols].copy()
final_df.to_csv('features_selected_subset.csv', index=False, encoding='utf-8-sig')
print('已保存 features_selected_subset.csv（最终子集数据）')

# 最后打印总结
print('\n总结：')
print('原始数值特征数:', len(numeric_cols))
print('按相关性阈值筛选后:', len(corr_selected))
print('VIF 迭代后保留特征数:', len(vif_selected))
print('输出文件: feature_correlations_with_target.csv, features_selected.csv, features_selected_subset.csv')
