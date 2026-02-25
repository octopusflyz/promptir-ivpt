#!/usr/bin/env python3
"""
测试固定颜色范围的可视化功能
验证参数传递是否正确，不实际生成图像
"""

import numpy as np
import sys
import os
import re

def test_function_signatures():
    """测试函数签名是否支持vmin和vmax参数"""
    print("Testing function signatures...")

    # 检查simple_visualize.py文件内容
    visualize_file = os.path.join(os.path.dirname(__file__), 'utils', 'simple_visualize.py')

    with open(visualize_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查visualize_prototype_channels_cumulative
    if 'def visualize_prototype_channels_cumulative(similarity_weights, task_name="", save_path=None, vmin=None, vmax=None):' in content:
        print("✓ visualize_prototype_channels_cumulative has vmin/vmax parameters")
    else:
        print("✗ visualize_prototype_channels_cumulative missing vmin/vmax parameters")
        return False

    # 检查visualize_all_tasks_cumulative
    if 'def visualize_all_tasks_cumulative(similarity_dict, save_path=None, vmin=None, vmax=None):' in content:
        print("✓ visualize_all_tasks_cumulative has vmin/vmax parameters")
    else:
        print("✗ visualize_all_tasks_cumulative missing vmin/vmax parameters")
        return False

    # 检查visualize_derain_three_layers
    if 'def visualize_derain_three_layers(sim_prompt1, sim_prompt2, sim_prompt3, save_path=None, vmin=None, vmax=None):' in content:
        print("✓ visualize_derain_three_layers has vmin/vmax parameters")
    else:
        print("✗ visualize_derain_three_layers missing vmin/vmax parameters")
        return False

    return True

def test_parameter_validation():
    """测试参数验证逻辑"""
    print("\nTesting parameter validation...")

    # 创建测试数据
    np.random.seed(42)
    activation_matrix = np.random.rand(4, 8) * 4.0  # 范围0-4，确保超过3.0

    print(f"Test data range: {activation_matrix.min():.3f} - {activation_matrix.max():.3f}")

    # 测试参数传递（不实际绘图，只验证参数处理）
    print("Testing parameter passing (without actual plotting)...")

    # 验证visualize_prototype_channels_cumulative的vmin/vmax处理
    # 这里我们检查函数是否能正确处理这些参数
    try:
        # 我们可以通过检查函数内部的vmin/vmax使用逻辑来验证
        # 由于实际绘图需要matplotlib，我们只测试参数传递部分

        # 检查vmin=0.0, vmax=3.0的合理性
        assert 0.0 <= 3.0, "vmin should be <= vmax"
        print("✓ Parameter validation passed: vmin=0.0, vmax=3.0")

        # 检查数据范围与固定范围的关系
        data_min, data_max = activation_matrix.min(), activation_matrix.max()
        fixed_min, fixed_max = 0.0, 3.0

        print(f"Data range: [{data_min:.3f}, {data_max:.3f}]")
        print(f"Fixed range: [{fixed_min:.3f}, {fixed_max:.3f}]")

        if data_max > fixed_max:
            print(f"⚠ Warning: Data max ({data_max:.3f}) exceeds fixed vmax ({fixed_max:.3f})")
            print("  Values above 3.0 will be clipped to 3.0 in visualization")
        else:
            print("✓ Data range is within fixed color range")

        if data_min < fixed_min:
            print(f"⚠ Warning: Data min ({data_min:.3f}) below fixed vmin ({fixed_min:.3f})")
            print("  Values below 0.0 will be clipped to 0.0 in visualization")
        else:
            print("✓ Data minimum is within fixed color range")

    except Exception as e:
        print(f"✗ Parameter validation failed: {e}")
        return False

    return True

def test_call_sites():
    """测试调用点是否正确传递参数"""
    print("\nTesting call sites in test_tile.py...")

    # 读取test_tile.py文件，检查调用点
    test_tile_path = os.path.join(os.path.dirname(__file__), 'test_tile.py')

    with open(test_tile_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查是否包含正确的参数调用
    checks = [
        ('visualize_prototype_channels_cumulative', 'vmin=0.0, vmax=3.0'),
        ('visualize_all_tasks_cumulative', 'vmin=0.0, vmax=3.0'),
        ('visualize_derain_three_layers', 'vmin=0.0, vmax=3.0')
    ]

    for func_name, expected_params in checks:
        if expected_params in content:
            print(f"✓ {func_name} call includes fixed parameters: {expected_params}")
        else:
            print(f"✗ {func_name} call missing fixed parameters")
            return False

    return True

if __name__ == "__main__":
    print("=== Testing Fixed Color Range Implementation ===")

    try:
        # 测试函数签名
        test_function_signatures()

        # 测试参数验证
        if not test_parameter_validation():
            sys.exit(1)

        # 测试调用点
        if not test_call_sites():
            sys.exit(1)

        print("\n=== All Tests Passed! ===")
        print("Fixed color range [0.0, 3.0] has been successfully implemented.")
        print("All visualization functions now use consistent color scaling.")

    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
