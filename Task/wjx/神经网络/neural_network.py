# -*- coding: utf-8 -*-
"""
神经网络模型（二分类版本）
用于预测儿童心理健康抑郁倾向

修复版本：
1. 改为二分类任务
2. 添加分类评估指标（准确率、召回率、精确率、F1等）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, precision_recall_curve, average_precision_score)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
import os
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# 检查GPU可用性
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


class DepressionNN(nn.Module):
    """
    用于抑郁预测的神经网络模型（二分类）
    """
    def __init__(self, input_size, hidden_sizes=[128, 64, 32], dropout_rate=0.3):
        """
        初始化神经网络
        
        参数:
            input_size: 输入特征数量
            hidden_sizes: 隐藏层神经元数量列表
            dropout_rate: Dropout比率
        """
        super(DepressionNN, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # 构建隐藏层
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # 输出层（二分类，输出1个logit）
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class DepressionNNDeep(nn.Module):
    """
    更深层的神经网络模型（带残差连接）
    """
    def __init__(self, input_size, dropout_rate=0.3):
        super(DepressionNNDeep, self).__init__()
        
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 残差块1
        self.res_block1 = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256)
        )
        
        self.middle_layer = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 残差块2
        self.res_block2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128)
        )
        
        self.output_layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # 输入层
        x = self.input_layer(x)
        
        # 残差块1
        residual = x
        x = self.res_block1(x)
        x = self.relu(x + residual)
        
        # 中间层
        x = self.middle_layer(x)
        
        # 残差块2
        residual = x
        x = self.res_block2(x)
        x = self.relu(x + residual)
        
        # 输出层
        x = self.output_layers(x)
        return x


def load_preprocessed_data(data_dir='./'):
    """
    加载预处理后的数据
    
    参数:
        data_dir: 数据目录
    返回:
        X_train, X_test, y_train, y_test, feature_names
    """
    train_data = pd.read_csv(os.path.join(data_dir, 'train_data_scaled.csv'))
    test_data = pd.read_csv(os.path.join(data_dir, 'test_data_scaled.csv'))
    
    # 读取特征名
    with open(os.path.join(data_dir, 'feature_names.txt'), 'r', encoding='utf-8') as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    # 目标变量列名（分类任务使用"抑郁标签"）
    target_col = '抑郁标签' if '抑郁标签' in train_data.columns else '抑郁'
    
    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col]
    X_test = test_data.drop(columns=[target_col])
    y_test = test_data[target_col]
    
    return X_train, X_test, y_train, y_test, feature_names


def create_data_loaders(X_train, y_train, X_test, y_test, batch_size=32):
    """
    创建PyTorch数据加载器
    """
    # 转换为张量
    X_train_tensor = torch.FloatTensor(X_train.values)
    y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1)
    X_test_tensor = torch.FloatTensor(X_test.values)
    y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1)
    
    # 创建数据集
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def train_model(model, train_loader, test_loader, epochs=100, lr=0.001, 
                weight_decay=1e-5, patience=15, pos_weight=None):
    """
    训练神经网络模型（二分类）
    
    参数:
        model: 神经网络模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        epochs: 训练轮数
        lr: 学习率
        weight_decay: L2正则化系数
        patience: 早停耐心值
        pos_weight: 正样本权重（用于处理类别不平衡）
    返回:
        model, train_losses, test_losses
    """
    model = model.to(device)
    
    # 使用带权重的BCE损失处理类别不平衡
    if pos_weight is not None:
        pos_weight_tensor = torch.tensor([pos_weight]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # 优化学习率调度：更早开始衰减，更小的衰减因子
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.3, patience=4, min_lr=1e-6)
    
    train_losses = []
    test_losses = []
    best_test_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                test_loss += loss.item() * X_batch.size(0)
        
        test_loss /= len(test_loader.dataset)
        test_losses.append(test_loss)
        
        # 学习率调整
        scheduler.step(test_loss)
        
        # 早停检查
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], '
                  f'Train Loss: {train_loss:.4f}, '
                  f'Test Loss: {test_loss:.4f}')
        
        if patience_counter >= patience:
            print(f'\n早停: 在第 {epoch+1} 轮停止训练')
            break
    
    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, train_losses, test_losses


def evaluate_model(model, test_loader, y_test):
    """
    评估分类模型性能
    """
    model.eval()
    all_logits = []
    
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            all_logits.extend(outputs.cpu().numpy().flatten())
    
    # 转换为概率和预测类别
    logits = np.array(all_logits)
    probs = 1 / (1 + np.exp(-logits))  # sigmoid
    predictions = (probs >= 0.5).astype(int)
    y_true = y_test.values
    
    # 计算各项分类指标
    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    
    # 计算AUC（如果有正负样本）
    try:
        auc = roc_auc_score(y_true, probs)
    except:
        auc = 0.0
    
    print("\n" + "=" * 50)
    print("模型评估结果（二分类）")
    print("=" * 50)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1分数 (F1-Score): {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, predictions)
    print(f"\n混淆矩阵:")
    print(f"              预测正常  预测抑郁")
    print(f"实际正常      {cm[0,0]:6d}    {cm[0,1]:6d}")
    print(f"实际抑郁      {cm[1,0]:6d}    {cm[1,1]:6d}")
    
    # 详细分类报告
    print(f"\n详细分类报告:")
    print(classification_report(y_true, predictions, 
                                target_names=['正常', '抑郁倾向'],
                                zero_division=0))
    
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'AUC': auc
    }
    
    return predictions, probs, metrics


def plot_training_history(train_losses, test_losses, save_path='training_history.png'):
    """
    绘制训练历史
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失', linewidth=2)
    plt.plot(test_losses, label='测试损失', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('神经网络训练过程', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"训练历史图已保存: {save_path}")


def plot_predictions(y_true, y_pred, y_probs, save_path='predictions.png'):
    """
    绘制分类结果可视化图
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 混淆矩阵热力图
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['正常', '抑郁倾向'],
                yticklabels=['正常', '抑郁倾向'])
    axes[0].set_xlabel('预测类别', fontsize=12)
    axes[0].set_ylabel('真实类别', fontsize=12)
    axes[0].set_title('混淆矩阵', fontsize=14)
    
    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)
    axes[1].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    axes[1].plot([0, 1], [0, 1], 'r--', linewidth=1, label='随机分类')
    axes[1].set_xlabel('假阳性率 (FPR)', fontsize=12)
    axes[1].set_ylabel('真阳性率 (TPR)', fontsize=12)
    axes[1].set_title('ROC曲线', fontsize=14)
    axes[1].legend(loc='lower right')
    axes[1].grid(True, alpha=0.3)
    
    # PR曲线
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_probs)
    ap = average_precision_score(y_true, y_probs)
    axes[2].plot(recall_curve, precision_curve, 'g-', linewidth=2, 
                 label=f'PR (AP = {ap:.3f})')
    axes[2].set_xlabel('召回率 (Recall)', fontsize=12)
    axes[2].set_ylabel('精确率 (Precision)', fontsize=12)
    axes[2].set_title('精确率-召回率曲线', fontsize=14)
    axes[2].legend(loc='lower left')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"分类结果图已保存: {save_path}")


def cross_validate(X, y, n_splits=5, hidden_sizes=[128, 64, 32], 
                   epochs=100, batch_size=32):
    """
    K折分层交叉验证（二分类）
    """
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'AUC': []}
    
    print(f"\n{'='*60}")
    print(f"{n_splits}折分层交叉验证")
    print(f"{'='*60}")
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
        print(f"\n--- Fold {fold+1}/{n_splits} ---")
        
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]
        
        # 计算正样本权重
        pos_weight = (y_train_fold == 0).sum() / (y_train_fold == 1).sum()
        
        # 创建数据加载器
        train_loader, val_loader = create_data_loaders(
            X_train_fold, y_train_fold, X_val_fold, y_val_fold, batch_size
        )
        
        # 创建并训练模型
        model = DepressionNN(X.shape[1], hidden_sizes)
        model, _, _ = train_model(model, train_loader, val_loader, 
                                  epochs=epochs, patience=10, pos_weight=pos_weight)
        
        # 评估
        _, _, metrics = evaluate_model(model, val_loader, y_val_fold)
        
        for key in cv_scores:
            cv_scores[key].append(metrics[key])
    
    # 计算平均分数
    print(f"\n{'='*60}")
    print("交叉验证结果汇总")
    print(f"{'='*60}")
    for key, values in cv_scores.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"{key}: {mean_val:.4f} ± {std_val:.4f}")
    
    return cv_scores


def main():
    """主函数"""
    print("=" * 60)
    print("神经网络模型训练（二分类：抑郁倾向预测）")
    print("=" * 60)
    
    # 检查预处理数据是否存在，如果不存在则先运行预处理
    if not os.path.exists('train_data_scaled.csv'):
        print("\n预处理数据不存在，先运行数据预处理...")
        import data_preprocessing
        data_preprocessing.main()
    
    # 加载预处理后的数据
    print("\n" + "=" * 60)
    print("加载预处理数据...")
    print("=" * 60)
    X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data('./')
    
    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    print(f"特征数量: {len(feature_names)}")
    print(f"\n训练集类别分布:")
    print(f"  正常 (0): {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
    print(f"  抑郁倾向 (1): {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
    
    # 计算正样本权重（处理类别不平衡）
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"\n正样本权重（用于处理类别不平衡）: {pos_weight:.2f}")
    
    # 创建数据加载器
    batch_size = 32
    train_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test, y_test, batch_size
    )
    
    # 模型配置（优化：更深更宽的网络）
    input_size = X_train.shape[1]
    hidden_sizes = [256, 128, 64, 32]  # 增加网络深度和宽度
    
    # 创建模型
    print("\n" + "=" * 60)
    print("创建神经网络模型（优化版）...")
    print("=" * 60)
    model = DepressionNN(input_size, hidden_sizes, dropout_rate=0.4)  # 增加dropout防止过拟合
    print(model)
    
    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params}")
    print(f"可训练参数量: {trainable_params}")
    
    # 训练模型（优化：调整学习率、正则化和早停策略）
    print("\n" + "=" * 60)
    print("开始训练模型（优化版）...")
    print("=" * 60)
    model, train_losses, test_losses = train_model(
        model, train_loader, test_loader,
        epochs=200,  # 增加训练轮数
        lr=0.0005,  # 降低学习率，更精细的训练
        weight_decay=5e-4,  # 增加L2正则化
        patience=25,  # 增加早停耐心值
        pos_weight=pos_weight  # 使用类别权重
    )
    
    # 评估模型
    predictions, probs, metrics = evaluate_model(model, test_loader, y_test)
    
    # 绘制图表
    print("\n" + "=" * 60)
    print("生成可视化图表...")
    print("=" * 60)
    plot_training_history(train_losses, test_losses, 'training_history.png')
    plot_predictions(y_test.values, predictions, probs, 'predictions.png')
    
    # 保存模型
    print("\n" + "=" * 60)
    print("保存模型...")
    print("=" * 60)
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_size': input_size,
        'hidden_sizes': hidden_sizes,
        'metrics': metrics
    }, 'depression_nn_model.pth')
    print("模型已保存: depression_nn_model.pth")
    
    # 保存预测结果
    results_df = pd.DataFrame({
        '真实标签': y_test.values,
        '预测标签': predictions,
        '预测概率': probs
    })
    results_df.to_csv('prediction_results.csv', index=False)
    print("预测结果已保存: prediction_results.csv")
    
    # K折交叉验证
    print("\n" + "=" * 60)
    print("进行5折交叉验证...")
    print("=" * 60)
    # 合并训练集和测试集进行交叉验证
    X_all = pd.concat([X_train, X_test], ignore_index=True)
    y_all = pd.concat([y_train, y_test], ignore_index=True)
    
    cv_scores = cross_validate(X_all, y_all, n_splits=5, 
                               hidden_sizes=hidden_sizes,
                               epochs=150, batch_size=32)  # 增加交叉验证的训练轮数
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
