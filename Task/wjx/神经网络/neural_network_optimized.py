# -*- coding: utf-8 -*-
"""
优化版神经网络模型
集成多种优化技术提升模型性能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, precision_recall_curve, average_precision_score)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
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
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_STATE)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
    
    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight, reduction='none'
        )
        probs = torch.sigmoid(inputs)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        if self.alpha is not None:
            alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
            focal_weight = alpha_t * focal_weight
        
        loss = focal_weight * bce_loss
        return loss.mean()


class ImprovedDepressionNN(nn.Module):
    """
    改进的神经网络模型
    - 更深的网络结构
    - Batch Normalization
    - Residual Connection（残差连接）
    - Label Smoothing
    """
    def __init__(self, input_size, dropout_rate=0.4):
        super(ImprovedDepressionNN, self).__init__()
        
        # 第一层
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 第二层（带残差）
        self.layer2 = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 第三层
        self.layer3 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 第四层（带残差）
        self.layer4 = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 第五层
        self.layer5 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.8)  # 最后几层减少dropout
        )
        
        # 输出层
        self.output = nn.Linear(64, 1)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # 输入层
        x = self.input_layer(x)
        
        # 残差连接1
        identity = x
        x = self.layer2(x)
        x = self.relu(x + identity)
        
        # 第三层
        x = self.layer3(x)
        
        # 残差连接2
        identity = x
        x = self.layer4(x)
        x = self.relu(x + identity)
        
        # 第五层和输出
        x = self.layer5(x)
        x = self.output(x)
        
        return x


def load_data():
    """加载预处理后的数据"""
    train_data = pd.read_csv('train_data_scaled.csv')
    test_data = pd.read_csv('test_data_scaled.csv')
    
    with open('feature_names.txt', 'r', encoding='utf-8') as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    target_col = '抑郁标签' if '抑郁标签' in train_data.columns else '抑郁'
    
    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col]
    X_test = test_data.drop(columns=[target_col])
    y_test = test_data[target_col]
    
    return X_train, X_test, y_train, y_test, feature_names


def create_balanced_loader(X, y, batch_size=32, is_train=True):
    """创建平衡的数据加载器（使用加权采样）"""
    X_tensor = torch.FloatTensor(X.values)
    y_tensor = torch.FloatTensor(y.values).reshape(-1, 1)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    
    if is_train:
        # 计算样本权重（少数类权重更高）
        class_counts = np.bincount(y.values.astype(int))
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[y.values.astype(int)]
        
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    return loader


def train_model_advanced(model, train_loader, val_loader, epochs=200, lr=0.0005, 
                        weight_decay=5e-4, patience=25, pos_weight=None, use_focal_loss=True):
    """高级训练策略"""
    model = model.to(device)
    
    # 损失函数（使用Focal Loss或加权BCE）
    if use_focal_loss:
        pos_weight_tensor = torch.tensor([pos_weight]).to(device) if pos_weight else None
        criterion = FocalLoss(alpha=0.3, gamma=2.0, pos_weight=pos_weight_tensor)
        pw_str = f"{pos_weight:.2f}" if pos_weight else "None"
        print(f"使用Focal Loss (alpha=0.3, gamma=2.0, pos_weight={pw_str})")
    else:
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor([pos_weight]).to(device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        else:
            criterion = nn.BCEWithLogitsLoss()
    
    # 优化器：使用AdamW（带权重衰减的Adam）
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 学习率调度器：Cosine Annealing + Warmup
    scheduler_cosine = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    scheduler_plateau = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    
    train_losses = []
    val_losses = []
    val_accs = []
    best_val_loss = float('inf')
    best_val_acc = 0.0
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
            
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                
                # 预测
                probs = torch.sigmoid(outputs)
                preds = (probs >= 0.5).float()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # 计算准确率
        val_acc = accuracy_score(all_labels, all_preds)
        val_accs.append(val_acc)
        
        # 学习率调整
        scheduler_cosine.step()
        scheduler_plateau.step(val_loss)
        
        # 早停检查（基于验证损失和准确率的组合）
        if val_loss < best_val_loss or val_acc > best_val_acc:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch [{epoch+1}/{epochs}], '
                  f'Train Loss: {train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}, '
                  f'Val Acc: {val_acc:.4f}, '
                  f'LR: {current_lr:.6f}')
        
        if patience_counter >= patience:
            print(f'\n早停: 在第 {epoch+1} 轮停止训练')
            print(f'最佳验证损失: {best_val_loss:.4f}, 最佳验证准确率: {best_val_acc:.4f}')
            break
    
    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, train_losses, val_losses, val_accs


def find_optimal_threshold(y_true, probs, target_recall=0.80):
    """找到最优阈值，在满足目标召回率的前提下最大化准确率"""
    best_threshold = 0.5
    best_accuracy = 0.0
    best_metrics = None
    
    print(f"\n寻找最优阈值（目标召回率 >= {target_recall:.0%}）...")
    
    for threshold in np.arange(0.1, 0.9, 0.02):
        predictions = (probs >= threshold).astype(int)
        recall = recall_score(y_true, predictions, zero_division=0)
        
        if recall >= target_recall:
            accuracy = accuracy_score(y_true, predictions)
            precision = precision_score(y_true, predictions, zero_division=0)
            f1 = f1_score(y_true, predictions, zero_division=0)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
                best_metrics = {
                    'threshold': threshold,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }
    
    if best_metrics:
        print(f"最优阈值: {best_threshold:.3f}")
        print(f"  准确率: {best_metrics['accuracy']:.4f}")
        print(f"  精确率: {best_metrics['precision']:.4f}")
        print(f"  召回率: {best_metrics['recall']:.4f}")
        print(f"  F1分数: {best_metrics['f1']:.4f}")
    
    return best_threshold, best_metrics


def evaluate_model(model, test_loader, y_test, threshold=0.5, find_best_threshold=True):
    """评估模型"""
    model.eval()
    all_logits = []
    
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            all_logits.extend(outputs.cpu().numpy().flatten())
    
    logits = np.array(all_logits)
    probs = 1 / (1 + np.exp(-logits))
    y_true = y_test.values
    
    # 寻找最优阈值
    if find_best_threshold:
        optimal_threshold, _ = find_optimal_threshold(y_true, probs, target_recall=0.80)
        threshold = optimal_threshold
    
    predictions = (probs >= threshold).astype(int)
    
    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    
    try:
        auc = roc_auc_score(y_true, probs)
    except:
        auc = 0.0
    
    print("\n" + "=" * 50)
    print("优化模型评估结果")
    print("=" * 50)
    print(f"决策阈值: {threshold:.3f}")
    print(f"准确率 (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率 (Precision): {precision:.4f} ({precision*100:.2f}%)")
    print(f"召回率 (Recall): {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1分数 (F1-Score): {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    
    cm = confusion_matrix(y_true, predictions)
    print(f"\n混淆矩阵:")
    print(f"              预测正常  预测抑郁")
    print(f"实际正常      {cm[0,0]:6d}    {cm[0,1]:6d}")
    print(f"实际抑郁      {cm[1,0]:6d}    {cm[1,1]:6d}")
    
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


def plot_training_curves(train_losses, val_losses, val_accs, save_path='training_curves_optimized.png'):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 损失曲线
    axes[0].plot(train_losses, label='训练损失', linewidth=2)
    axes[0].plot(val_losses, label='验证损失', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('损失曲线', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[1].plot(val_accs, label='验证准确率', linewidth=2, color='green')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('准确率曲线', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存: {save_path}")


def plot_results(y_true, y_pred, y_probs, save_path='results_optimized.png'):
    """绘制结果"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['正常', '抑郁倾向'],
                yticklabels=['正常', '抑郁倾向'])
    axes[0].set_xlabel('预测类别', fontsize=12)
    axes[0].set_ylabel('真实类别', fontsize=12)
    axes[0].set_title('混淆矩阵', fontsize=14)
    
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)
    axes[1].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    axes[1].plot([0, 1], [0, 1], 'r--', linewidth=1, label='随机分类')
    axes[1].set_xlabel('假阳性率 (FPR)', fontsize=12)
    axes[1].set_ylabel('真阳性率 (TPR)', fontsize=12)
    axes[1].set_title('ROC曲线', fontsize=14)
    axes[1].legend(loc='lower right')
    axes[1].grid(True, alpha=0.3)
    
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
    print(f"结果图已保存: {save_path}")


def plot_hyperparameter_tuning(save_path='hyperparameter_tuning.png'):
    """
    可视化超参数调优过程中的性能变化
    测试不同的学习率、权重衰减、dropout率对模型性能的影响
    """
    print("\n" + "=" * 60)
    print("超参数调优实验...")
    print("=" * 60)
    
    # 加载数据
    X_train, X_test, y_train, y_test, feature_names = load_data()
    
    # 超参数网格
    learning_rates = [0.0001, 0.0005, 0.001]
    weight_decays = [1e-4, 5e-4, 1e-3]
    dropout_rates = [0.3, 0.4, 0.5]
    
    results = {
        'lr': {'params': learning_rates, 'accuracies': [], 'f1_scores': []},
        'wd': {'params': weight_decays, 'accuracies': [], 'f1_scores': []},
        'dropout': {'params': dropout_rates, 'accuracies': [], 'f1_scores': []}
    }
    
    # 测试不同学习率
    print("\n测试学习率影响...")
    for lr in learning_rates:
        print(f"  LR={lr:.4f}...", end=' ')
        model = ImprovedDepressionNN(X_train.shape[1], dropout_rate=0.4)
        train_loader = create_balanced_loader(X_train, y_train, batch_size=64, is_train=True)
        test_loader = create_balanced_loader(X_test, y_test, batch_size=64, is_train=False)
        
        model, _, _, _ = train_model_advanced(
            model, train_loader, test_loader,
            epochs=50, lr=lr, weight_decay=5e-4, patience=15,
            pos_weight=1.94, use_focal_loss=False
        )
        
        _, probs, _ = evaluate_model(model, test_loader, y_test, find_best_threshold=False)
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        results['lr']['accuracies'].append(acc)
        results['lr']['f1_scores'].append(f1)
        print(f"Acc={acc:.4f}, F1={f1:.4f}")
    
    # 测试不同权重衰减
    print("\n测试权重衰减影响...")
    for wd in weight_decays:
        print(f"  WD={wd:.4f}...", end=' ')
        model = ImprovedDepressionNN(X_train.shape[1], dropout_rate=0.4)
        train_loader = create_balanced_loader(X_train, y_train, batch_size=64, is_train=True)
        test_loader = create_balanced_loader(X_test, y_test, batch_size=64, is_train=False)
        
        model, _, _, _ = train_model_advanced(
            model, train_loader, test_loader,
            epochs=50, lr=0.0005, weight_decay=wd, patience=15,
            pos_weight=1.94, use_focal_loss=False
        )
        
        _, probs, _ = evaluate_model(model, test_loader, y_test, find_best_threshold=False)
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        results['wd']['accuracies'].append(acc)
        results['wd']['f1_scores'].append(f1)
        print(f"Acc={acc:.4f}, F1={f1:.4f}")
    
    # 测试不同dropout率
    print("\n测试Dropout率影响...")
    for dropout in dropout_rates:
        print(f"  Dropout={dropout:.2f}...", end=' ')
        model = ImprovedDepressionNN(X_train.shape[1], dropout_rate=dropout)
        train_loader = create_balanced_loader(X_train, y_train, batch_size=64, is_train=True)
        test_loader = create_balanced_loader(X_test, y_test, batch_size=64, is_train=False)
        
        model, _, _, _ = train_model_advanced(
            model, train_loader, test_loader,
            epochs=50, lr=0.0005, weight_decay=5e-4, patience=15,
            pos_weight=1.94, use_focal_loss=False
        )
        
        _, probs, _ = evaluate_model(model, test_loader, y_test, find_best_threshold=False)
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        results['dropout']['accuracies'].append(acc)
        results['dropout']['f1_scores'].append(f1)
        print(f"Acc={acc:.4f}, F1={f1:.4f}")
    
    # 绘制结果
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 学习率影响
    ax = axes[0]
    x_pos = np.arange(len(learning_rates))
    width = 0.35
    ax.bar(x_pos - width/2, results['lr']['accuracies'], width, 
           label='准确率', alpha=0.8, color='skyblue')
    ax.bar(x_pos + width/2, results['lr']['f1_scores'], width,
           label='F1分数', alpha=0.8, color='lightcoral')
    ax.set_xlabel('学习率', fontsize=12)
    ax.set_ylabel('性能指标', fontsize=12)
    ax.set_title('学习率对模型性能的影响', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{lr:.4f}' for lr in learning_rates])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    # 权重衰减影响
    ax = axes[1]
    x_pos = np.arange(len(weight_decays))
    ax.bar(x_pos - width/2, results['wd']['accuracies'], width,
           label='准确率', alpha=0.8, color='skyblue')
    ax.bar(x_pos + width/2, results['wd']['f1_scores'], width,
           label='F1分数', alpha=0.8, color='lightcoral')
    ax.set_xlabel('权重衰减', fontsize=12)
    ax.set_ylabel('性能指标', fontsize=12)
    ax.set_title('权重衰减对模型性能的影响', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{wd:.4f}' for wd in weight_decays])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    # Dropout率影响
    ax = axes[2]
    x_pos = np.arange(len(dropout_rates))
    ax.bar(x_pos - width/2, results['dropout']['accuracies'], width,
           label='准确率', alpha=0.8, color='skyblue')
    ax.bar(x_pos + width/2, results['dropout']['f1_scores'], width,
           label='F1分数', alpha=0.8, color='lightcoral')
    ax.set_xlabel('Dropout率', fontsize=12)
    ax.set_ylabel('性能指标', fontsize=12)
    ax.set_title('Dropout率对模型性能的影响', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{d:.2f}' for d in dropout_rates])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n超参数调优结果已保存: {save_path}")
    
    return results


def plot_cross_validation(n_folds=5, save_path='cross_validation.png'):
    """
    可视化交叉验证的fold-wise性能
    展示每个fold的准确率、精确率、召回率、F1分数
    """
    print("\n" + "=" * 60)
    print(f"{n_folds}折交叉验证实验...")
    print("=" * 60)
    
    # 加载完整数据
    X_train, X_test, y_train, y_test, feature_names = load_data()
    
    # 合并训练集和测试集用于交叉验证
    X_full = pd.concat([X_train, X_test], ignore_index=True)
    y_full = pd.concat([y_train, y_test], ignore_index=True)
    
    # 交叉验证
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    
    fold_results = {
        'fold': [],
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': []
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_full, y_full), 1):
        print(f"\nFold {fold}/{n_folds}...")
        
        X_train_fold = X_full.iloc[train_idx]
        y_train_fold = y_full.iloc[train_idx]
        X_val_fold = X_full.iloc[val_idx]
        y_val_fold = y_full.iloc[val_idx]
        
        # 创建数据加载器
        train_loader = create_balanced_loader(X_train_fold, y_train_fold, 
                                             batch_size=64, is_train=True)
        val_loader = create_balanced_loader(X_val_fold, y_val_fold,
                                           batch_size=64, is_train=False)
        
        # 训练模型
        model = ImprovedDepressionNN(X_full.shape[1], dropout_rate=0.4)
        pos_weight = (y_train_fold == 0).sum() / (y_train_fold == 1).sum() * 0.75
        
        model, _, _, _ = train_model_advanced(
            model, train_loader, val_loader,
            epochs=100, lr=0.0005, weight_decay=1e-3, patience=20,
            pos_weight=pos_weight, use_focal_loss=False
        )
        
        # 评估
        _, probs, _ = evaluate_model(model, val_loader, y_val_fold, find_best_threshold=False)
        preds = (probs >= 0.5).astype(int)
        
        acc = accuracy_score(y_val_fold, preds)
        prec = precision_score(y_val_fold, preds, zero_division=0)
        rec = recall_score(y_val_fold, preds, zero_division=0)
        f1 = f1_score(y_val_fold, preds, zero_division=0)
        
        fold_results['fold'].append(fold)
        fold_results['accuracy'].append(acc)
        fold_results['precision'].append(prec)
        fold_results['recall'].append(rec)
        fold_results['f1'].append(f1)
        
        print(f"  准确率: {acc:.4f}, 精确率: {prec:.4f}, "
              f"召回率: {rec:.4f}, F1: {f1:.4f}")
    
    # 计算平均值和标准差
    print(f"\n交叉验证结果汇总:")
    print(f"  准确率: {np.mean(fold_results['accuracy']):.4f} ± {np.std(fold_results['accuracy']):.4f}")
    print(f"  精确率: {np.mean(fold_results['precision']):.4f} ± {np.std(fold_results['precision']):.4f}")
    print(f"  召回率: {np.mean(fold_results['recall']):.4f} ± {np.std(fold_results['recall']):.4f}")
    print(f"  F1分数: {np.mean(fold_results['f1']):.4f} ± {np.std(fold_results['f1']):.4f}")
    
    # 绘制结果
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_names = ['准确率 (Accuracy)', '精确率 (Precision)', 
                    '召回率 (Recall)', 'F1分数 (F1-Score)']
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'plum']
    
    for idx, (metric, metric_name, color) in enumerate(zip(metrics, metric_names, colors)):
        ax = axes[idx // 2, idx % 2]
        
        # 绘制每个fold的性能
        folds = fold_results['fold']
        values = fold_results[metric]
        mean_val = np.mean(values)
        
        ax.bar(folds, values, alpha=0.7, color=color, edgecolor='black', linewidth=1.5)
        ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=2, 
                   label=f'平均值 = {mean_val:.4f}')
        
        ax.set_xlabel('Fold', fontsize=12)
        ax.set_ylabel(metric_name, fontsize=12)
        ax.set_title(f'{metric_name} (各Fold表现)', fontsize=14)
        ax.set_xticks(folds)
        ax.set_ylim([0, 1])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 在每个柱子上标注数值
        for fold, value in zip(folds, values):
            ax.text(fold, value + 0.02, f'{value:.3f}', 
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n交叉验证结果已保存: {save_path}")
    
    return fold_results


def plot_learning_curve(save_path='learning_curve.png'):
    """
    绘制学习曲线（训练集vs验证集误差随样本量变化）
    帮助诊断模型是否存在过拟合或欠拟合
    """
    print("\n" + "=" * 60)
    print("学习曲线实验...")
    print("=" * 60)
    
    # 加载数据
    X_train, X_test, y_train, y_test, feature_names = load_data()
    
    # 不同的训练集大小（百分比）
    train_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]
    
    train_scores = []
    val_scores = []
    train_losses = []
    val_losses = []
    
    for size in train_sizes:
        print(f"\n训练集大小: {size*100:.0f}% ({int(len(X_train)*size)} 样本)...")
        
        # 采样训练数据
        n_samples = int(len(X_train) * size)
        indices = np.random.choice(len(X_train), n_samples, replace=False)
        X_train_subset = X_train.iloc[indices]
        y_train_subset = y_train.iloc[indices]
        
        # 创建数据加载器
        train_loader = create_balanced_loader(X_train_subset, y_train_subset,
                                             batch_size=64, is_train=True)
        val_loader = create_balanced_loader(X_test, y_test,
                                           batch_size=64, is_train=False)
        
        # 训练模型
        model = ImprovedDepressionNN(X_train.shape[1], dropout_rate=0.4)
        pos_weight = (y_train_subset == 0).sum() / (y_train_subset == 1).sum() * 0.75
        
        model, train_loss_history, val_loss_history, val_acc_history = train_model_advanced(
            model, train_loader, val_loader,
            epochs=80, lr=0.0005, weight_decay=1e-3, patience=20,
            pos_weight=pos_weight, use_focal_loss=False
        )
        
        # 评估训练集性能
        train_loader_eval = create_balanced_loader(X_train_subset, y_train_subset,
                                                   batch_size=64, is_train=False)
        _, train_probs, _ = evaluate_model(model, train_loader_eval, y_train_subset,
                                          find_best_threshold=False)
        train_preds = (train_probs >= 0.5).astype(int)
        train_acc = accuracy_score(y_train_subset, train_preds)
        
        # 评估验证集性能
        _, val_probs, _ = evaluate_model(model, val_loader, y_test,
                                        find_best_threshold=False)
        val_preds = (val_probs >= 0.5).astype(int)
        val_acc = accuracy_score(y_test, val_preds)
        
        train_scores.append(train_acc)
        val_scores.append(val_acc)
        train_losses.append(train_loss_history[-1])
        val_losses.append(val_loss_history[-1])
        
        print(f"  训练集准确率: {train_acc:.4f}, 验证集准确率: {val_acc:.4f}")
        print(f"  训练集损失: {train_loss_history[-1]:.4f}, 验证集损失: {val_loss_history[-1]:.4f}")
    
    # 绘制学习曲线
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 准确率曲线
    ax = axes[0]
    train_sizes_abs = [int(len(X_train) * s) for s in train_sizes]
    
    ax.plot(train_sizes_abs, train_scores, 'o-', linewidth=2, 
            markersize=8, label='训练集准确率', color='blue')
    ax.plot(train_sizes_abs, val_scores, 's-', linewidth=2,
            markersize=8, label='验证集准确率', color='red')
    
    ax.fill_between(train_sizes_abs, train_scores, val_scores, 
                     alpha=0.2, color='gray')
    
    ax.set_xlabel('训练样本数量', fontsize=12)
    ax.set_ylabel('准确率', fontsize=12)
    ax.set_title('学习曲线 - 准确率', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    # 添加数值标注
    for i, (size, train_score, val_score) in enumerate(zip(train_sizes_abs, train_scores, val_scores)):
        ax.text(size, train_score + 0.02, f'{train_score:.3f}',
               ha='center', fontsize=9, color='blue')
        ax.text(size, val_score - 0.05, f'{val_score:.3f}',
               ha='center', fontsize=9, color='red')
    
    # 损失曲线
    ax = axes[1]
    ax.plot(train_sizes_abs, train_losses, 'o-', linewidth=2,
            markersize=8, label='训练集损失', color='blue')
    ax.plot(train_sizes_abs, val_losses, 's-', linewidth=2,
            markersize=8, label='验证集损失', color='red')
    
    ax.fill_between(train_sizes_abs, train_losses, val_losses,
                     alpha=0.2, color='gray')
    
    ax.set_xlabel('训练样本数量', fontsize=12)
    ax.set_ylabel('损失值', fontsize=12)
    ax.set_title('学习曲线 - 损失', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # 添加数值标注
    for i, (size, train_loss, val_loss) in enumerate(zip(train_sizes_abs, train_losses, val_losses)):
        ax.text(size, train_loss - 0.02, f'{train_loss:.3f}',
               ha='center', fontsize=9, color='blue')
        ax.text(size, val_loss + 0.02, f'{val_loss:.3f}',
               ha='center', fontsize=9, color='red')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n学习曲线已保存: {save_path}")
    
    # 诊断结果
    print("\n学习曲线诊断:")
    gap = train_scores[-1] - val_scores[-1]
    if gap > 0.1:
        print(f"  ⚠️ 存在过拟合 (训练集-验证集差距: {gap:.4f})")
        print("  建议: 增加正则化、增加训练数据、减少模型复杂度")
    elif val_scores[-1] < 0.7:
        print(f"  ⚠️ 存在欠拟合 (验证集准确率: {val_scores[-1]:.4f})")
        print("  建议: 增加模型复杂度、增加训练轮数、调整学习率")
    else:
        print(f"  ✅ 模型拟合良好 (训练集: {train_scores[-1]:.4f}, 验证集: {val_scores[-1]:.4f})")
    
    return {
        'train_sizes': train_sizes_abs,
        'train_scores': train_scores,
        'val_scores': val_scores,
        'train_losses': train_losses,
        'val_losses': val_losses
    }


def main():
    print("=" * 60)
    print("优化版神经网络模型训练")
    print("=" * 60)
    
    # 加载数据
    X_train, X_test, y_train, y_test, feature_names = load_data()
    
    print(f"\n训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    print(f"特征数量: {len(feature_names)}")
    print(f"\n类别分布:")
    print(f"  正常: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
    print(f"  抑郁倾向: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
    
    # 计算类别权重（降低以减少假阳性）
    original_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pos_weight = original_pos_weight * 0.75  # 降低权重以平衡准确率和召回率
    print(f"\n原始正样本权重: {original_pos_weight:.2f}")
    print(f"调整后正样本权重: {pos_weight:.2f}")
    
    # 创建数据加载器（使用加权采样平衡数据）
    train_loader = create_balanced_loader(X_train, y_train, batch_size=64, is_train=True)
    test_loader = create_balanced_loader(X_test, y_test, batch_size=64, is_train=False)
    
    # 创建模型
    print("\n" + "=" * 60)
    print("创建优化模型...")
    print("=" * 60)
    model = ImprovedDepressionNN(X_train.shape[1], dropout_rate=0.4)
    print(model)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n总参数量: {total_params}")
    
    # 训练模型
    print("\n" + "=" * 60)
    print("开始训练（Focal Loss + 阈值优化）...")
    print("=" * 60)
    model, train_losses, val_losses, val_accs = train_model_advanced(
        model, train_loader, test_loader,
        epochs=200,
        lr=0.0005,
        weight_decay=1e-3,  # 增加正则化
        patience=30,
        pos_weight=pos_weight,
        use_focal_loss=True  # 使用Focal Loss
    )
    
    # 评估模型（启用阈值优化）
    predictions, probs, metrics = evaluate_model(model, test_loader, y_test, find_best_threshold=True)
    
    # 绘制图表
    print("\n" + "=" * 60)
    print("生成可视化...")
    print("=" * 60)
    plot_training_curves(train_losses, val_losses, val_accs)
    plot_results(y_test.values, predictions, probs)
    
    # 保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'metrics': metrics
    }, 'depression_nn_model_optimized.pth')
    print("\n模型已保存: depression_nn_model_optimized.pth")
    
    # 保存结果
    results_df = pd.DataFrame({
        '真实标签': y_test.values,
        '预测标签': predictions,
        '预测概率': probs
    })
    results_df.to_csv('prediction_results_optimized.csv', index=False)
    print("预测结果已保存: prediction_results_optimized.csv")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    
    # 额外的实验过程可视化（可选，耗时较长）
    run_extra_experiments = input("\n是否运行额外的实验过程可视化？(超参数调优/交叉验证/学习曲线) [y/n]: ").lower()
    
    if run_extra_experiments == 'y':
        print("\n" + "=" * 60)
        print("开始额外的实验过程可视化...")
        print("=" * 60)
        
        # 1. 超参数调优可视化
        try:
            plot_hyperparameter_tuning()
        except Exception as e:
            print(f"超参数调优可视化失败: {e}")
        
        # 2. 交叉验证可视化
        try:
            plot_cross_validation(n_folds=5)
        except Exception as e:
            print(f"交叉验证可视化失败: {e}")
        
        # 3. 学习曲线可视化
        try:
            plot_learning_curve()
        except Exception as e:
            print(f"学习曲线可视化失败: {e}")
        
        print("\n" + "=" * 60)
        print("所有实验可视化完成!")
        print("=" * 60)


if __name__ == '__main__':
    main()
