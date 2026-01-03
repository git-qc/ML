# -*- coding: utf-8 -*-
"""
实验过程可视化脚本
独立运行以生成超参数调优、交叉验证、学习曲线的可视化结果
"""

import sys
import os

# 导入主模块中的可视化函数
from neural_network_optimized import (
    plot_hyperparameter_tuning,
    plot_cross_validation,
    plot_learning_curve
)


def main():
    """运行所有实验过程可视化"""
    print("=" * 70)
    print("神经网络实验过程可视化")
    print("=" * 70)
    print("\n本脚本将生成以下可视化:")
    print("  1. 超参数调优过程的性能变化曲线")
    print("  2. 交叉验证的fold-wise性能分析")
    print("  3. 学习曲线(训练集vs验证集误差随样本量变化)")
    print("\n⚠️ 警告: 这些实验需要较长时间运行(约20-40分钟)")
    print("=" * 70)
    
    choice = input("\n请选择要运行的实验:\n"
                  "  1 - 超参数调优可视化 (约10分钟)\n"
                  "  2 - 交叉验证可视化 (约15分钟)\n"
                  "  3 - 学习曲线可视化 (约10分钟)\n"
                  "  4 - 运行全部实验 (约35分钟)\n"
                  "  0 - 退出\n"
                  "请输入选项 [0-4]: ")
    
    try:
        if choice == '1':
            print("\n" + "=" * 70)
            print("开始超参数调优可视化...")
            print("=" * 70)
            results = plot_hyperparameter_tuning()
            print("\n✅ 超参数调优可视化完成!")
            print(f"   图表已保存: hyperparameter_tuning.png")
            
        elif choice == '2':
            print("\n" + "=" * 70)
            print("开始交叉验证可视化...")
            print("=" * 70)
            results = plot_cross_validation(n_folds=5)
            print("\n✅ 交叉验证可视化完成!")
            print(f"   图表已保存: cross_validation.png")
            
        elif choice == '3':
            print("\n" + "=" * 70)
            print("开始学习曲线可视化...")
            print("=" * 70)
            results = plot_learning_curve()
            print("\n✅ 学习曲线可视化完成!")
            print(f"   图表已保存: learning_curve.png")
            
        elif choice == '4':
            print("\n" + "=" * 70)
            print("开始运行全部实验...")
            print("=" * 70)
            
            # 1. 超参数调优
            print("\n[1/3] 超参数调优可视化...")
            try:
                plot_hyperparameter_tuning()
                print("✅ 超参数调优完成")
            except Exception as e:
                print(f"❌ 超参数调优失败: {e}")
            
            # 2. 交叉验证
            print("\n[2/3] 交叉验证可视化...")
            try:
                plot_cross_validation(n_folds=5)
                print("✅ 交叉验证完成")
            except Exception as e:
                print(f"❌ 交叉验证失败: {e}")
            
            # 3. 学习曲线
            print("\n[3/3] 学习曲线可视化...")
            try:
                plot_learning_curve()
                print("✅ 学习曲线完成")
            except Exception as e:
                print(f"❌ 学习曲线失败: {e}")
            
            print("\n" + "=" * 70)
            print("✅ 所有实验可视化完成!")
            print("=" * 70)
            print("\n生成的图表:")
            print("  - hyperparameter_tuning.png  (超参数调优)")
            print("  - cross_validation.png       (交叉验证)")
            print("  - learning_curve.png         (学习曲线)")
            
        elif choice == '0':
            print("\n已退出")
            return
        else:
            print("\n无效的选项，请输入0-4之间的数字")
            
    except KeyboardInterrupt:
        print("\n\n⚠️ 用户中断执行")
    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
