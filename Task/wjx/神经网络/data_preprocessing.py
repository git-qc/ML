# -*- coding: utf-8 -*-
"""
数据标准化预处理模块
用于神经网络模型训练前的数据预处理

修复版本：
1. 移除CDI相关特征，避免数据泄露
2. 将回归任务转为二分类任务（是否抑郁）
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import joblib
import os

# 设置随机种子，确保结果可复现
RANDOM_STATE = 42

# CDI抑郁量表相关的列（需要排除，避免数据泄露）
CDI_COLUMNS = [
    'CDI1', 'CDI2', 'CDI3', 'CDI4', 'CDI5', 'CDI6', 'CDI7', 'CDI8', 'CDI9', 'CDI10',
    'CDI11', 'CDI12', 'CDI13', 'CDI14', 'CDI15', 'CDI16', 'CDI17', 'CDI18', 'CDI19', 'CDI20',
    'CDI21', 'CDI22', 'CDI23', 'CDI24', 'CDI25', 'CDI26', 'CDI27',
    'RCDI2', 'RCDI5', 'RCDI7', 'RCDI8', 'RCDI10', 'RCDI11', 'RCDI13', 'RCDI15', 
    'RCDI17', 'RCDI20', 'RCDI21', 'RCDI25', 'RCDI26'
]

# 抑郁分类阈值（根据CDI量表临床标准，19分以上为抑郁倾向）
DEPRESSION_THRESHOLD = 19


def load_data(file_path):
    """
    加载数据集
    
    参数:
        file_path: 数据文件路径
    返回:
        df: 加载的DataFrame
    """
    df = pd.read_csv(file_path)
    print(f"数据集形状: {df.shape}")
    print(f"列名数量: {len(df.columns)}")
    return df


def remove_leakage_features(df):
    """
    移除可能导致数据泄露的特征（CDI量表题目）
    
    参数:
        df: 原始数据DataFrame
    返回:
        df: 移除泄露特征后的DataFrame
    """
    # 找出数据中存在的CDI相关列
    cols_to_remove = [col for col in CDI_COLUMNS if col in df.columns]
    
    if cols_to_remove:
        print(f"\n⚠️ 发现 {len(cols_to_remove)} 个CDI相关特征（可能导致数据泄露）")
        print(f"移除的特征: {cols_to_remove}")
        df = df.drop(columns=cols_to_remove)
    
    return df


def create_binary_label(y, threshold=DEPRESSION_THRESHOLD):
    """
    将连续的抑郁分数转换为二分类标签
    
    参数:
        y: 连续的抑郁分数
        threshold: 分类阈值，默认19分（CDI临床标准）
    返回:
        y_binary: 二分类标签（0=正常, 1=抑郁倾向）
    """
    y_binary = (y >= threshold).astype(int)
    
    print(f"\n抑郁分类阈值: {threshold} 分")
    print(f"正常 (0): {(y_binary == 0).sum()} 人 ({(y_binary == 0).mean()*100:.1f}%)")
    print(f"抑郁倾向 (1): {(y_binary == 1).sum()} 人 ({(y_binary == 1).mean()*100:.1f}%)")
    
    return y_binary


def preprocess_data(df, target_col='抑郁', id_col='问卷编号', 
                    scaler_type='standard', test_size=0.2,
                    remove_leakage=True, binary_classification=True):
    """
    数据预处理：包括缺失值处理、特征与目标分离、数据标准化、训练测试集划分
    
    参数:
        df: 原始数据DataFrame
        target_col: 目标变量列名
        id_col: ID列名（需要排除）
        scaler_type: 标准化类型，'standard'为Z-score标准化，'minmax'为Min-Max归一化
        test_size: 测试集比例
        remove_leakage: 是否移除数据泄露特征
        binary_classification: 是否转为二分类任务
    返回:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, imputer
    """
    # 复制数据，避免修改原始数据
    data = df.copy()
    
    # 移除ID列
    if id_col in data.columns:
        data = data.drop(columns=[id_col])
    
    # 移除数据泄露特征
    if remove_leakage:
        data = remove_leakage_features(data)
    
    # 分离特征和目标变量
    if target_col not in data.columns:
        raise ValueError(f"目标变量 '{target_col}' 不在数据集中")
    
    X = data.drop(columns=[target_col])
    y = data[target_col]
    
    # 移除非数值列
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        print(f"\n移除非数值列: {non_numeric_cols}")
        X = X.select_dtypes(include=[np.number])
    
    # 保存特征名
    feature_names = X.columns.tolist()
    print(f"\n最终特征数量: {len(feature_names)}")
    print(f"特征列表: {feature_names}")
    
    # 移除全为缺失值的列
    all_nan_cols = X.columns[X.isnull().all()].tolist()
    if all_nan_cols:
        print(f"\n移除全为缺失值的列: {all_nan_cols}")
        X = X.drop(columns=all_nan_cols)
        feature_names = X.columns.tolist()
        print(f"移除后特征数量: {len(feature_names)}")
    
    # 处理缺失值 - 使用中位数填充
    print(f"\n处理缺失值...")
    print(f"处理前缺失值数量: {X.isnull().sum().sum()}")
    
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=feature_names)
    
    # 处理目标变量的缺失值
    y_missing = y.isnull().sum()
    if y_missing > 0:
        print(f"目标变量存在 {y_missing} 个缺失值，将删除这些样本")
        valid_idx = ~y.isnull()
        X = X[valid_idx]
        y = y[valid_idx]
    
    print(f"处理后样本数量: {len(y)}")
    
    # 转换为二分类任务
    if binary_classification:
        y = create_binary_label(y, DEPRESSION_THRESHOLD)
    
    # 划分训练集和测试集（分层抽样，保持类别比例）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE,
        stratify=y if binary_classification else None
    )
    
    print(f"\n训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    
    if binary_classification:
        print(f"\n训练集类别分布:")
        print(f"  正常 (0): {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
        print(f"  抑郁倾向 (1): {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
        print(f"\n测试集类别分布:")
        print(f"  正常 (0): {(y_test == 0).sum()} ({(y_test == 0).mean()*100:.1f}%)")
        print(f"  抑郁倾向 (1): {(y_test == 1).sum()} ({(y_test == 1).mean()*100:.1f}%)")
    
    # 数据标准化
    if scaler_type == 'standard':
        scaler = StandardScaler()
        print("\n使用Z-score标准化 (StandardScaler)")
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
        print("\n使用Min-Max归一化 (MinMaxScaler)")
    else:
        raise ValueError(f"不支持的标准化类型: {scaler_type}")
    
    # 拟合并转换训练集
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 使用相同的scaler转换测试集
    X_test_scaled = scaler.transform(X_test)
    
    # 转换为DataFrame以便查看
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)
    
    # 重置索引
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    
    print(f"\n标准化后训练集统计信息:")
    print(f"均值范围: [{X_train_scaled.mean().min():.4f}, {X_train_scaled.mean().max():.4f}]")
    print(f"标准差范围: [{X_train_scaled.std().min():.4f}, {X_train_scaled.std().max():.4f}]")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, imputer


def save_preprocessed_data(X_train, X_test, y_train, y_test, 
                           scaler, imputer, feature_names, output_dir,
                           is_classification=True):
    """
    保存预处理后的数据和相关对象
    
    参数:
        X_train, X_test: 标准化后的特征数据
        y_train, y_test: 目标变量
        scaler: 标准化器
        imputer: 缺失值填充器
        feature_names: 特征名列表
        output_dir: 输出目录
        is_classification: 是否为分类任务
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 目标变量列名
    target_name = '抑郁标签' if is_classification else '抑郁'
    
    # 保存标准化后的数据
    train_data = X_train.copy()
    train_data[target_name] = y_train.values
    train_data.to_csv(os.path.join(output_dir, 'train_data_scaled.csv'), index=False)
    
    test_data = X_test.copy()
    test_data[target_name] = y_test.values
    test_data.to_csv(os.path.join(output_dir, 'test_data_scaled.csv'), index=False)
    
    # 保存scaler和imputer对象
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    joblib.dump(imputer, os.path.join(output_dir, 'imputer.pkl'))
    
    # 保存特征名
    with open(os.path.join(output_dir, 'feature_names.txt'), 'w', encoding='utf-8') as f:
        for name in feature_names:
            f.write(f"{name}\n")
    
    # 保存配置信息
    config = {
        'is_classification': is_classification,
        'depression_threshold': DEPRESSION_THRESHOLD,
        'n_features': len(feature_names),
        'n_train_samples': len(y_train),
        'n_test_samples': len(y_test)
    }
    joblib.dump(config, os.path.join(output_dir, 'config.pkl'))
    
    print(f"\n预处理数据已保存到: {output_dir}")


def main():
    """主函数"""
    # 使用完整的数据集（包含所有特征）
    data_path = '../特征选择/data_for_modeling.csv'
    output_dir = './'
    
    # 加载数据
    print("=" * 60)
    print("加载数据...")
    print("=" * 60)
    df = load_data(data_path)
    
    # 数据预处理
    print("\n" + "=" * 60)
    print("数据预处理（移除数据泄露特征 + 二分类任务）...")
    print("=" * 60)
    X_train, X_test, y_train, y_test, scaler, feature_names, imputer = preprocess_data(
        df, 
        target_col='抑郁',
        id_col='问卷编号',
        scaler_type='standard',
        test_size=0.2,
        remove_leakage=True,  # 移除CDI特征，避免数据泄露
        binary_classification=True  # 转为二分类任务
    )
    
    # 保存预处理后的数据
    print("\n" + "=" * 60)
    print("保存预处理数据...")
    print("=" * 60)
    save_preprocessed_data(
        X_train, X_test, y_train, y_test,
        scaler, imputer, feature_names, output_dir,
        is_classification=True
    )
    
    # 显示数据预览
    print("\n" + "=" * 60)
    print("标准化后的训练数据预览（前5行）:")
    print("=" * 60)
    print(X_train.head())
    
    print("\n目标变量（二分类标签）分布:")
    print(y_train.value_counts())


if __name__ == '__main__':
    main()
