# -*- coding: utf-8 -*-
"""
快速运行学习曲线可视化
"""

import sys
import os

# 确保能导入模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neural_network_optimized import plot_learning_curve

if __name__ == '__main__':
    print("=" * 70)
    print("学习曲线可视化实验")
    print("=" * 70)
    print("\n此实验将:")
    print("  - 测试5个不同训练样本量 (20%, 40%, 60%, 80%, 100%)")
    print("  - 展示训练集和验证集的性能变化")
    print("  - 诊断过拟合/欠拟合情况")
    print("\n预计运行时间: 10-15分钟")
    print("=" * 70)
    
    try:
        results = plot_learning_curve()
        print("\n" + "=" * 70)
        print("✅ 学习曲线可视化完成!")
        print("=" * 70)
        print("\n生成的文件:")
        print("  📊 learning_curve.png")
        print("\n结果摘要:")
        print(f"  训练集准确率: {results['train_scores']}")
        print(f"  验证集准确率: {results['val_scores']}")
        print(f"  最终差距: {results['train_scores'][-1] - results['val_scores'][-1]:.4f}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ 用户中断执行")
    except Exception as e:
        print(f"\n❌ 执行失败: {e}")
        import traceback
        traceback.print_exc()
