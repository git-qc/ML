# -*- coding: utf-8 -*-
"""
快速测试可视化函数
使用更少的参数来快速验证功能
"""

import sys
import os

# 导入主模块中的可视化函数
from neural_network_optimized import (
    plot_hyperparameter_tuning,
    plot_cross_validation,
    plot_learning_curve
)


def test_hyperparameter_tuning():
    """测试超参数调优可视化（简化版）"""
    print("\n" + "=" * 60)
    print("测试: 超参数调优可视化")
    print("=" * 60)
    try:
        # 使用更少的参数组合进行测试
        plot_hyperparameter_tuning(save_path='test_hyperparameter_tuning.png')
        print("✅ 超参数调优可视化测试通过")
        return True
    except Exception as e:
        print(f"❌ 超参数调优可视化测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cross_validation():
    """测试交叉验证可视化（3折）"""
    print("\n" + "=" * 60)
    print("测试: 交叉验证可视化 (3折)")
    print("=" * 60)
    try:
        plot_cross_validation(n_folds=3, save_path='test_cross_validation.png')
        print("✅ 交叉验证可视化测试通过")
        return True
    except Exception as e:
        print(f"❌ 交叉验证可视化测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_learning_curve():
    """测试学习曲线可视化（3个样本点）"""
    print("\n" + "=" * 60)
    print("测试: 学习曲线可视化")
    print("=" * 60)
    try:
        plot_learning_curve(save_path='test_learning_curve.png')
        print("✅ 学习曲线可视化测试通过")
        return True
    except Exception as e:
        print(f"❌ 学习曲线可视化测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("实验过程可视化功能测试")
    print("=" * 60)
    print("\n选择要测试的功能:")
    print("  1 - 超参数调优可视化")
    print("  2 - 交叉验证可视化 (3折)")
    print("  3 - 学习曲线可视化")
    print("  4 - 测试所有功能")
    
    choice = input("\n请输入选项 [1-4]: ").strip()
    
    results = []
    
    if choice == '1':
        results.append(test_hyperparameter_tuning())
    elif choice == '2':
        results.append(test_cross_validation())
    elif choice == '3':
        results.append(test_learning_curve())
    elif choice == '4':
        results.append(test_hyperparameter_tuning())
        results.append(test_cross_validation())
        results.append(test_learning_curve())
    else:
        print("无效的选项")
        return
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    print(f"通过: {sum(results)}/{len(results)}")
    if all(results):
        print("✅ 所有测试通过!")
    else:
        print("⚠️ 部分测试失败，请检查错误信息")


if __name__ == '__main__':
    main()
