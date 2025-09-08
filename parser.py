#!/usr/bin/env python3

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'WenQuanYi Zen Hei'
plt.rcParams["axes.unicode_minus"] = False


def parse_softmax_tuning_file(file_path):
    """解析 softmax 自动调优结果文件"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # 按分隔符分割各个配置段
    sections = content.split('=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=')
    
    results = []
    
    for section in sections:
        if not section.strip():
            continue
        
        lines = section.strip().split('\n')
        
        # 解析范围信息
        range_info = lines[0].strip()
        
        # 提取 S 和 R 的范围
        s_range = ""
        r_range = ""
        if "S:" in range_info and "R:" in range_info:
            s_part = range_info.split("R:")[0]
            r_part = range_info.split("R:")[1]
            
            s_range = s_part.replace("{", "").replace("S:", "").strip()
            r_range = r_part.replace("}", "").strip()
        
        # 解析基准分数和最佳分数
        baseline_score = None
        best_score = None
        
        for line in lines:
            if "baseline_score:" in line:
                baseline_score = float(line.split("baseline_score:")[1].strip())
            elif "best_score:" in line:
                best_score = float(line.split("best_score:")[1].strip())
        
        # 提取最优参数
        best_candidate_json = ""
        candidate_start = False
        
        for i, line in enumerate(lines):
            if "best_candidate:" in line:
                candidate_start = True
                continue
            
            if candidate_start and line.strip():
                best_candidate_json += line
        
        # 处理JSON部分
        try:
            if best_candidate_json:
                best_candidate = json.loads(best_candidate_json)
                
                # 提取参数值
                params = {}
                for param in best_candidate:
                    params[param['name']] = param['value']
                
                # 计算性能提升
                improvement = (baseline_score / best_score) if best_score else None
                
                results.append({
                    'S_range': s_range,
                    'R_range': r_range,
                    'baseline_score': baseline_score,
                    'best_score': best_score,
                    'improvement': improvement,
                    'warp_num': params.get('warp_num'),
                    'tree_reduce_num': params.get('tree_reduce_num'),
                    'spatial_inner_num': params.get('spatial_inner_num')
                })
        except json.JSONDecodeError:
            print(f"解析JSON失败: {best_candidate_json}")
    
    return results



def analyze_results(opname, results, pytorch_results_file):
    """分析解析出的结果"""
    df = pd.DataFrame(results)

    pytorch_df = None
    if pytorch_results_file and os.path.exists(pytorch_results_file):
        with open(pytorch_results_file, 'r') as f:
            pytorch_data = json.load(f)
        pytorch_df = pd.DataFrame(pytorch_data)
        
        # 为了便于比较，将 PyTorch 结果转换为与自动调优结果相同的范围格式
        pytorch_df['S_range'] = pytorch_df['dim1'].apply(lambda x: f"{x[0]+1 if x[0]!=2 else 2}-{x[1]+1 if x[1]!=4096 else 4096}")
        pytorch_df['R_range'] = pytorch_df['dim2'].apply(lambda x: f"{x[0]+1 if x[0]!=2 else 2}-{x[1]+1 if x[1]!=4096 else 4096}")

    print(pytorch_df)

    # 计算平均性能提升
    avg_improvement = df['improvement'].mean()
    max_improvement = df['improvement'].max()
    max_improved_case = df.loc[df['improvement'].idxmax()]
    
    print(f"平均性能提升: {avg_improvement:.2f}x")
    print(f"最大性能提升: {max_improvement:.2f}x")
    print(f"最大提升情况: S={max_improved_case['S_range']}, R={max_improved_case['R_range']}")
    print(f"基准耗时: {max_improved_case['baseline_score']:.3f}，优化后耗时: {max_improved_case['best_score']:.3f}")
    
    # 分析最佳参数
    print("\n最佳参数统计:")
    for param in ['warp_num', 'tree_reduce_num', 'spatial_inner_num']:
        value_counts = df[param].value_counts()
        most_common = value_counts.idxmax()
        print(f"{param}: 最常见值 = {most_common}，出现次数 = {value_counts[most_common]}次")
    

    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df)
    # 准备子图数据
    # 解析S和R范围的第一个数字作为排序依据
    def extract_first_number(range_str):
        try:
            # 从形如"2-128"的字符串中提取第一个数字
            return int(range_str.split('-')[0])
        except (ValueError, IndexError):
            return 0  # 如果解析失败则返回0
    
    # 按第一个数字排序
    s_ranges = sorted(df['S_range'].unique(), key=extract_first_number)
    r_ranges = sorted(df['R_range'].unique(), key=extract_first_number)
    
    # 创建子图网格，S_range为纵坐标从上到下，R_range为横坐标从左到右
    fig, axes = plt.subplots(len(s_ranges), len(r_ranges), figsize=(20, 15))  # 移除共享轴以显示每个子图的纵坐标
    # fig.suptitle('Softmax 自动调优性能对比', fontsize=16, y=0.98)
    
    # 设置柱状图颜色
    
    baseline_color = '#8ECFC9'  # 基准柱状颜色
    torch_color = '#FFBE7A'     # torch柱状颜色
    ours_color = '#FA7F6F'      # 优化后柱状颜色
    
    # 记录每行最大的baseline值用于缩放
    max_baselines = []
    for s_range in s_ranges:
        row_data = df[df['S_range'] == s_range]
        max_baselines.append(row_data['baseline_score'].max())
    
    # 创建图例的虚拟条形图
    legend_fig = plt.figure(figsize=(3, 1))
    legend_ax = legend_fig.add_subplot(111)
    legend_ax.bar(['Baseline'], [1], color=baseline_color, label='Baseline')
    legend_ax.bar(['Torch'], [1], color=torch_color, label='Torch')
    legend_ax.bar(['Ours'], [1], color=ours_color, label='Ours')
    legend_handles, legend_labels = legend_ax.get_legend_handles_labels()
    plt.close(legend_fig)
    
    # 在主图上添加图例
    fig.legend(legend_handles, legend_labels, loc='upper center', 
               bbox_to_anchor=(0.5, 0.96), ncol=3, fontsize=16)
    
    # 填充每个子图
    for i, s_range in enumerate(s_ranges):
        for j, r_range in enumerate(r_ranges):
            # 获取当前S和R范围的数据

            data = df[(df['S_range'] == s_range) & (df['R_range'] == r_range)]
            torch_data = pytorch_df[(pytorch_df['S_range'] == s_range) & (pytorch_df['R_range'] == r_range)]    
            
            if not data.empty:
                ax = axes[i, j]
                
                # 提取数据
                torch = torch_data['time'].values[0]
                baseline = data['baseline_score'].values[0]
                best = data['best_score'].values[0]
                speedup = baseline / best
                
                # 创建柱状图数据
                x = ['Baseline', 'Torch', 'Ours']
                heights = [baseline, torch, best]
                
                # 绘制柱状图
                bars = ax.bar(x, heights, color=[baseline_color, torch_color, ours_color])
                
                # 在Ours柱子上添加加速比
                ax.text(bars[2].get_x() + bars[2].get_width()/2., bars[2].get_height() + 0.1,
                       f'{speedup:.1f}x', ha='center', va='bottom', fontsize=12)
                
                # 确保显示y轴
                ax.yaxis.set_visible(True)
                
                # 设置标题和标签
                if j == 0:  # 第一列
                    ax.set_ylabel(f'S: {s_range}', rotation=90, labelpad=15, fontsize=14)
                
                if i == 0:  # 第一行
                    ax.set_title(f'R: {r_range}', fontsize=14)

                ax.grid(alpha=0.3)
            else:
                # 如果没有数据，则隐藏子图
                axes[i, j].axis('off')
    
    # 添加S_range总标签
    fig.text(0.03, 0.5, '运行时间 (ms)', va='center', rotation='vertical', fontsize=18)
    
    # 调整布局，给图例和y轴标签留出更多空间
    plt.tight_layout(rect=[0.05, 0.05, 0.98, 0.93])
    
    # 保存图表
    plt.savefig(f'{opname}_a100.png', dpi=400, bbox_inches='tight')
    print(f"结果可视化已保存为 {opname}_a100.png")
    


if __name__ == "__main__":
    paddle_path = "/home/chenxianjie/tests/tune_log/NVGPU_NVIDIA_A100_PCIE_40GB/"
    
    
    # opname = "softmax"
    # file_path = paddle_path + "softmax_autotune/SR_(2_4096)_(2_4096)__2025_05_10_03_01_49.csv"
    # torch_path = "/home/chenxianjie/bench/benchmark_results/softmax_pytorch_jit.json"

    # opname = "layernorm"
    # file_path = paddle_path + "layernorm_autotune/SR_(2_4096)_(2_4096)__2025_05_10_04_42_47.csv"
    # torch_path = "/home/chenxianjie/bench/benchmark_results/layernorm_pytorch.json"

    opname = "RMSNorm"
    file_path = paddle_path + "RMSNorm_autotune/SR_(2_4096)_(2_4096)__2025_05_10_14_41_31.csv"
    torch_path = "/home/chenxianjie/bench/benchmark_results/rmsnorm_pytorch_jit.json"

    if not os.path.exists(file_path):
        print(f"错误: 文件不存在 {file_path}")
        exit(1)
    
    results = parse_softmax_tuning_file(file_path)
    if results:
        analyze_results(opname, results, torch_path)
        
        # 将结果保存为CSV
        output_csv = "softmax_tuning_analysis.csv"
        pd.DataFrame(results).to_csv(output_csv, index=False)
        print(f"分析结果已保存为 {output_csv}")
    else:
        print("未能解析出有效结果")

    from matplotlib import font_manager

    font_paths = font_manager.findSystemFonts()
    fonts = [font_manager.FontProperties(fname=path).get_name() for path in font_paths]
    for font in sorted(set(fonts)):
        print(font)

