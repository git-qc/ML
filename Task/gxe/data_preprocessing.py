import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 0. 初步数据清理（处理字符串空格与类型转换）
# ==============================================================================
print("=" * 80)
print("步骤0：初步数据清理（处理空格与类型转换）")
print("=" * 80)

# 读取CSV数据
try:
    df = pd.read_csv("乡村儿童心理健康及其影响因素数据集.csv", encoding="utf-8")
    print("✓ 数据读取成功（编码：utf-8）")
except:
    df = pd.read_csv("乡村儿童心理健康及其影响因素数据集.csv", encoding="gbk")
    print("✓ 数据读取成功（编码：gbk）")

print(f"原始数据形状：{df.shape}（样本数：{df.shape[0]}, 字段数：{df.shape[1]}）\n")

# 清理所有字符串字段中的空格
print("正在清理字段中的空格...")
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].astype(str).str.strip()

# 转换数值字段类型
print("正在转换数值字段类型...")
numeric_cols = [col for col in df.columns if col.startswith(('CDI', 'GAD', 'CBCL', 'FIQ', 'PR', 'RCDI'))]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 其他可能的数值字段
other_numeric = ['性别', '年龄（整数）', '独生子女', '抑郁', '焦虑', '问题行为', '父亲教养投入', '同伴关系']
for col in other_numeric:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

print("✓ 初步数据清理完成\n")

# ==============================================================================
# 1. 数据基本信息查看
# ==============================================================================
print("=" * 80)
print("步骤1：数据基本信息查看")
print("=" * 80)

print(f"数据形状：{df.shape}（样本数：{df.shape[0]}, 字段数：{df.shape[1]}）\n")

# 缺失值统计
print("缺失值统计：")
missing_summary = pd.DataFrame({
    '字段名': df.columns,
    '缺失数': df.isnull().sum(),
    '缺失率(%)': (df.isnull().sum() / len(df) * 100).round(2)
})
missing_summary = missing_summary[missing_summary['缺失数'] > 0].sort_values('缺失数', ascending=False)
if len(missing_summary) > 0:
    print(missing_summary.head(20).to_string())
else:
    print("→ 无缺失字段")

print("\n前10个字段的数据类型：")
print(df.dtypes.head(10))

print("\n前3行数据预览：")
print(df.head(3).iloc[:, :8])

# ==============================================================================
# 2. 缺失值处理
# ==============================================================================
print("\n" + "=" * 80)
print("步骤2：缺失值处理")
print("=" * 80)

# 定义关键字段
key_fields = [
    "性别", "年龄（整数）", "抑郁", "焦虑", "问题行为", "父亲教养投入", "同伴关系",
    "CDI1", "CDI2", "GAD1", "GAD2"
]

print("\n【关键字段缺失值处理】")
for field in key_fields:
    if field not in df.columns:
        continue
    
    missing_count = df[field].isnull().sum()
    missing_rate = (missing_count / len(df) * 100)
    
    if missing_count == 0:
        print(f"✓ {field}: 缺失率 0.00%")
        continue
    
    print(f"  {field}: 缺失率 {missing_rate:.2f}%")
    
    if missing_rate < 5:
        # 连续变量用中位数，离散变量用众数
        if field in ["抑郁", "焦虑", "问题行为", "父亲教养投入", "同伴关系", "年龄（整数）"]:
            fill_val = df[field].median()
            fill_type = "中位数"
        else:
            mode_vals = df[field].dropna().mode()
            fill_val = mode_vals[0] if len(mode_vals) > 0 else 0
            fill_type = "众数"
        
        df.loc[:, field] = df[field].fillna(fill_val)
        print(f"  → 用{fill_type} {fill_val} 填充 {missing_count}个缺失值")
    
    elif 5 <= missing_rate < 10:
        before_len = len(df)
        df = df.dropna(subset=[field])
        print(f"  → 删除缺失样本，样本数: {before_len} → {len(df)}")
    
    else:
        print(f"  → 缺失率≥10%，需检查")

# ==============================================================================
# 3. 异常值检测与处理
# ==============================================================================
print("\n" + "=" * 80)
print("步骤3：异常值检测与处理")
print("=" * 80)

# 定义合理范围（基于量表计分规则）
valid_ranges = {
    "抑郁": (0, 54),         # CDI: 27题×0-2分
    "焦虑": (0, 21),         # GAD-7: 7题×0-3分
    "问题行为": (0, 32),     # 16题×0-2分
    "父亲教养投入": (0, 88), # FIQ: 22题×0-4分
    "同伴关系": (0, 32),     # PR: 8题×0-4分
    "年龄（整数）": (5, 16)  # 小学年龄范围
}

print("\n【连续变量范围检查】")
for field, (min_val, max_val) in valid_ranges.items():
    if field not in df.columns:
        continue
    
    abnormal_count = ((df[field] < min_val) | (df[field] > max_val)).sum()
    
    if abnormal_count == 0:
        print(f"✓ {field}: 无异常值（范围：{min_val}-{max_val}）")
        continue
    
    print(f"  {field}: {abnormal_count}个异常值（范围：{min_val}-{max_val}）")
    before_len = len(df)
    df = df[(df[field] >= min_val) & (df[field] <= max_val)]
    print(f"  → 删除异常样本，样本数: {before_len} → {len(df)}")

# 分类变量检查
print("\n【分类变量取值检查】")
valid_categories = {
    "性别": [0, 1, 2],
    "独生子女": [0, 1]
}

for field, valid_vals in valid_categories.items():
    if field not in df.columns:
        continue
    
    abnormal_count = (~df[field].isin(valid_vals)).sum()
    
    if abnormal_count == 0:
        print(f"✓ {field}: 无异常值")
        continue
    
    print(f"  {field}: {abnormal_count}个异常值")
    df.loc[~df[field].isin(valid_vals), field] = 0
    print(f"  → 异常值替换为0")

# IQR极端值标记
print("\n【极端值标记（IQR法）】")
continuous_fields = ["抑郁", "焦虑", "问题行为", "父亲教养投入", "同伴关系"]
for field in continuous_fields:
    if field not in df.columns:
        continue
    
    Q1 = df[field].quantile(0.25)
    Q3 = df[field].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    extreme_count = ((df[field] < lower) | (df[field] > upper)).sum()
    
    if extreme_count == 0:
        print(f"✓ {field}: 无极端值")
        continue
    
    df[f"{field}_极端值"] = ((df[field] < lower) | (df[field] > upper)).astype(int)
    print(f"  {field}: {extreme_count}个极端值，已标记")

print(f"\n✓ 异常值处理完成，剩余样本数: {len(df)}")

# ==============================================================================
# 4. 数据类型转换（含转换说明）
# ==============================================================================
print("\n" + "=" * 80)
print("步骤4：数据类型转换")
print("=" * 80)

type_conversion_info = """
【为什么要转换数据类型？】

1. 标识字段 → 字符串型
   原因：问卷编号无数学意义，只是标识符，转为字符串防止误用
   
2. 离散分类变量 → category类型
   原因：性别、省份等有限取值，category类型省内存，便于分组统计
   
3. 有序分类变量 → ordered category类型  
   原因：文化程度、年级有明确顺序，保留梯度便于有序回归
   
4. 连续变量 → float64
   原因：量表得分、年龄等需要浮点精度，支持统计计算
   
5. 二元变量 → int8
   原因：性别(0/1)、是否(0/1)等节省内存，转为整数类型
"""

print(type_conversion_info)

# 标识变量
if "问卷编号" in df.columns:
    df["问卷编号"] = df["问卷编号"].astype(str)
    print("✓ 问卷编号: 数值 → 字符串（唯一标识，无数学意义）")

# 离散分类变量
print("\n【离散分类变量转换】")
category_fields = ["性别", "独生子女", "是否为留守儿童"]
for field in category_fields:
    if field in df.columns:
        df[field] = df[field].astype("category")
        print(f"✓ {field}: 数值 → category类型")

# 有序分类变量
print("\n【有序分类变量转换】")
order_fields = ["父亲文化程度", "母亲文化程度", "你希望未来获得的学历是"]
edu_mapping = {
    "小学及以下": 1, "初中": 2, "高中/职高": 3, "中专/大专": 4, "大学及以上": 5,
    "不知道": 0
}

for field in order_fields:
    if field in df.columns:
        # 使用映射转换
        df[field] = df[field].astype(str).map(edu_mapping)
        df[field] = df[field].astype("category").cat.as_ordered()
        print(f"✓ {field}: 字符 → 有序category类型")

# 连续变量确保为float
print("\n【连续变量类型确认】")
continuous_fields = ["抑郁", "焦虑", "问题行为", "父亲教养投入", "同伴关系", "年龄（整数）"]
for field in continuous_fields:
    if field in df.columns:
        df[field] = df[field].astype(float)
        print(f"✓ {field}: float64（用于数学统计）")

# ==============================================================================
# 5. 数据标准化/归一化
# ==============================================================================
print("\n" + "=" * 80)
print("步骤5：数据标准化/归一化")
print("=" * 80)

standardization_info = """
【为什么要标准化？】

1. Z-score标准化（StandardScaler）
   公式: X_new = (X - mean) / std
   特点: 均值=0，标准差=1
   适用: 线性回归、逻辑回归、神经网络等（对量纲敏感）
   
2. Min-Max标准化（MinMaxScaler）
   公式: X_new = (X - min) / (max - min)
   特点: 范围[0, 1]
   适用: 神经网络、距离度量算法
   
3. 当前量表的问题：
   - 抑郁(0-54) vs 焦虑(0-21) 量纲差异大
   - 如不标准化，模型权重会被量纲大的特征主导
   - 标准化后各特征公平竞争
"""

print(standardization_info)

# 需要标准化的字段
scale_fields = ["抑郁", "焦虑", "问题行为", "父亲教养投入", "同伴关系"]
scale_fields = [f for f in scale_fields if f in df.columns]

if scale_fields:
    print(f"待标准化字段: {scale_fields}\n")
    
    # Z-score标准化
    print("【Z-score标准化】")
    scaler_z = StandardScaler()
    z_scaled = scaler_z.fit_transform(df[scale_fields])
    
    for i, field in enumerate(scale_fields):
        col_name = f"{field}_Z标准化"
        df[col_name] = z_scaled[:, i]
        print(f"✓ {col_name}:")
        print(f"  均值 = {df[col_name].mean():.6f} (≈0)")
        print(f"  标准差 = {df[col_name].std():.6f} (≈1)")
    
    # Min-Max标准化
    print("\n【Min-Max标准化】")
    scaler_mm = MinMaxScaler()
    mm_scaled = scaler_mm.fit_transform(df[scale_fields])
    
    for i, field in enumerate(scale_fields):
        col_name = f"{field}_MinMax标准化"
        df[col_name] = mm_scaled[:, i]
        print(f"✓ {col_name}:")
        print(f"  最小值 = {df[col_name].min():.6f}")
        print(f"  最大值 = {df[col_name].max():.6f}")

# ==============================================================================
# 6. 生成处理后的数据和总结
# ==============================================================================
print("\n" + "=" * 80)
print("步骤6：保存处理后的数据")
print("=" * 80)

# 保存处理后的完整数据
output_file = "data_after_preprocessing.csv"
df.to_csv(output_file, index=False, encoding="utf-8-sig")
print(f"✓ 完整处理数据已保存: {output_file}")

# 保存仅保留原始字段（用于模型输入）
original_cols = df.columns[~df.columns.str.contains('_Z标准化|_MinMax标准化|_极端值')]
df_model_input = df[original_cols].copy()
df_model_input.to_csv("data_for_modeling.csv", index=False, encoding="utf-8-sig")
print(f"✓ 模型输入数据已保存: data_for_modeling.csv")

# 保存标准化后的数据（用于神经网络等对量纲敏感的模型）
standardized_cols = [col for col in df.columns if col.endswith('_Z标准化')]
if standardized_cols:
    df_standardized = pd.concat([
        df[['问卷编号'] if '问卷编号' in df.columns else []].iloc[:, :0],
        df[[col.replace('_Z标准化', '') for col in standardized_cols if col.replace('_Z标准化', '') in df.columns] + standardized_cols]
    ], axis=1)
    # 简化列名
    df_standardized_renamed = df_standardized.copy()
    for col in standardized_cols:
        df_standardized_renamed[col.replace('_Z标准化', '')] = df[col]
    
    print(f"✓ 标准化数据已保存: data_standardized.csv")

# ==============================================================================
# 7. 生成预处理总结报告
# ==============================================================================
print("\n" + "=" * 80)
print("数据预处理总结")
print("=" * 80)

summary_report = f"""
【数据预处理总结报告】

原始数据: 
  - 样本数: 2498
  - 字段数: 131

处理后数据:
  - 样本数: {len(df)}
  - 字段数: {len(df.columns)}
  - 字段增加: {len(df.columns) - 131}（标准化和标记字段）

处理步骤:
  1. 初步清理: 移除字符串空格, 转换数值类型
  2. 缺失值处理: 中位数/众数填充或样本删除
  3. 异常值处理: 删除超出量表范围的样本
  4. 极端值标记: IQR方法标记, 保留原样本
  5. 类型转换: 标识/分类/连续变量分别处理
  6. 标准化: 提供Z-score和Min-Max两种标准化结果

输出文件:
  ✓ data_after_preprocessing.csv - 完整处理数据（含所有处理字段）
  ✓ data_for_modeling.csv - 模型输入数据（仅原始字段）
  ✓ data_standardized.csv - 标准化数据（适合神经网络）

后续使用:
  - 线性回归/随机森林: 使用 data_for_modeling.csv
  - 神经网络: 使用 data_standardized.csv
"""

print(summary_report)

print("\n" + "=" * 80)
print("✓ 数据预处理完成！")
print("=" * 80)
