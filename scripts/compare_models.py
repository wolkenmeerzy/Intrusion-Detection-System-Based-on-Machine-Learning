import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_auc_score, f1_score, precision_score, recall_score,
    precision_recall_curve, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time

warnings.filterwarnings('ignore')

# --- 配置部分 ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained_models')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'model_comparison')

os.makedirs(RESULT_DIR, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_data():
    """加载验证集数据"""
    val_path = os.path.join(PROC_DATA_DIR, 'val_preprocessed.csv')

    if not os.path.exists(val_path):
        print(f"错误：未找到验证集文件 {val_path}")
        return None, None

    print("正在加载验证集数据...")
    df_val = pd.read_csv(val_path)

    y_val = df_val['label'].values
    X_val = df_val.drop(columns=['label']).values

    print(f"验证集样本数：{X_val.shape[0]}, 特征数：{X_val.shape[1]}")
    return X_val, y_val


def load_models():
    """加载所有要对比的模型"""
    models = {}

    # 定义模型文件列表
    model_files = {
        'Random Forest': 'random_forest_model.pkl',
        'XGBoost': 'xgboost_model.pkl',
    }

    for name, filename in model_files.items():
        model_path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(model_path):
            print(f"加载模型：{name}")
            models[name] = joblib.load(model_path)
            # 获取文件大小
            file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
            print(f"  模型大小：{file_size:.2f} MB")
        else:
            print(f"警告：模型文件不存在 {model_path}")

    return models


def evaluate_models(models, X_val, y_val):
    """评估所有模型并返回结果"""
    results = {}

    for name, model in models.items():
        print(f"\n评估模型：{name}")
        start_time = time.time()

        # 预测
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        predict_time = time.time() - start_time

        # 计算指标
        acc = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred)
        recall = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_proba)

        # 混淆矩阵
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

        results[name] = {
            'model': model,
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc,
            'true_positive': tp,
            'false_positive': fp,
            'true_negative': tn,
            'false_negative': fn,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'predict_time': predict_time
        }

        print(f"  准确率：{acc:.4f}")
        print(f"  精确率：{precision:.4f}")
        print(f"  召回率：{recall:.4f}")
        print(f"  F1 分数：{f1:.4f}")
        print(f"  AUC-ROC: {auc:.4f}")
        print(f"  预测时间：{predict_time:.4f}s")

    return results


def create_comparison_report(results):
    """创建对比报告"""
    print("\n" + "=" * 60)
    print("模型对比报告")
    print("=" * 60)

    # 基础指标对比
    print("\n【1. 核心指标对比】")
    print("-" * 80)
    print(f"{'模型':<15} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1 分数':<10} {'AUC-ROC':<10}")
    print("-" * 80)

    for name, data in results.items():
        print(f"{name:<15} {data['accuracy']:<10.4f} {data['precision']:<10.4f} "
              f"{data['recall']:<10.4f} {data['f1_score']:<10.4f} {data['auc_roc']:<10.4f}")

    # 混淆矩阵对比
    print("\n【2. 混淆矩阵对比】")
    print("-" * 80)
    print(f"{'模型':<15} {'TP':<8} {'FP':<8} {'TN':<8} {'FN':<8} {'漏检率':<10} {'误报率':<10}")
    print("-" * 80)

    for name, data in results.items():
        fnr = data['false_negative'] / (data['true_positive'] + data['false_negative']) * 100
        fpr = data['false_positive'] / (data['true_negative'] + data['false_positive']) * 100
        print(f"{name:<15} {data['true_positive']:<8} {data['false_positive']:<8} "
              f"{data['true_negative']:<8} {data['false_negative']:<8} {fnr:<10.2f}% {fpr:<10.2f}%")

    # 排名
    print("\n【3. 模型排名】")
    print("-" * 40)

    metrics = ['accuracy', 'f1_score', 'auc_roc', 'recall']
    metric_names = {'accuracy': '准确率', 'f1_score': 'F1 分数', 'auc_roc': 'AUC-ROC', 'recall': '召回率'}

    for metric in metrics:
        sorted_models = sorted(results.items(), key=lambda x: x[1][metric], reverse=True)
        print(f"\n{metric_names[metric]}排名:")
        for i, (name, data) in enumerate(sorted_models, 1):
            print(f"  {i}. {name}: {data[metric]:.4f}")

    # 最佳模型
    print("\n【4. 综合最佳模型】")
    print("-" * 40)
    best_f1 = max(results.items(), key=lambda x: x[1]['f1_score'])
    best_recall = max(results.items(), key=lambda x: x[1]['recall'])
    print(f"F1 分数最佳：{best_f1[0]} ({best_f1[1]['f1_score']:.4f})")
    print(f"召回率最佳：{best_recall[0]} ({best_recall[1]['recall']:.4f})")

    print("=" * 60)


def plot_comparison_charts(results, save_dir):
    """绘制对比图表"""
    print("\n生成对比图表...")

    names = list(results.keys())
    n_models = len(names)

    # 创建图表
    fig = plt.figure(figsize=(16, 12))

    # 1. 指标柱状图对比
    ax1 = fig.add_subplot(2, 3, 1)
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_labels = ['准确率', '精确率', '召回率', 'F1 分数']
    x = np.arange(len(metrics))
    width = 0.35

    for i, (name, data) in enumerate(results.items()):
        values = [data[m] for m in metrics]
        ax1.bar(x + i * width, values, width, label=name)

    ax1.set_xlabel('指标')
    ax1.set_ylabel('分数')
    ax1.set_title('核心指标对比', fontsize=12, fontweight='bold')
    ax1.set_xticks(x + width / 2)
    ax1.set_xticklabels(metric_labels, rotation=15)
    ax1.legend()
    ax1.set_ylim(0.95, 1.0)
    ax1.grid(axis='y', alpha=0.3)

    # 2. AUC-ROC 对比
    ax2 = fig.add_subplot(2, 3, 2)
    for name, data in results.items():
        ax2.bar(name, data['auc_roc'], label=name)
    ax2.set_ylabel('AUC-ROC 分数')
    ax2.set_title('AUC-ROC 对比', fontsize=12, fontweight='bold')
    ax2.set_ylim(0.99, 1.0)
    ax2.grid(axis='y', alpha=0.3)

    # 3. 混淆矩阵热力图（多个子图）
    ax3 = fig.add_subplot(2, 3, 3)
    cm1 = np.array([[results[names[0]]['true_negative'], results[names[0]]['false_positive']],
                    [results[names[0]]['false_negative'], results[names[0]]['true_positive']]])
    sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues', ax=ax3,
                xticklabels=['预测正常', '预测攻击'],
                yticklabels=['实际正常', '实际攻击'])
    ax3.set_title(f'{names[0]} 混淆矩阵', fontsize=10, fontweight='bold')
    ax3.set_ylabel('实际标签')
    ax3.set_xlabel('预测标签')

    ax4 = fig.add_subplot(2, 3, 4)
    cm2 = np.array([[results[names[1]]['true_negative'], results[names[1]]['false_positive']],
                    [results[names[1]]['false_negative'], results[names[1]]['true_positive']]])
    sns.heatmap(cm2, annot=True, fmt='d', cmap='Greens', ax=ax4,
                xticklabels=['预测正常', '预测攻击'],
                yticklabels=['实际正常', '实际攻击'])
    ax4.set_title(f'{names[1]} 混淆矩阵', fontsize=10, fontweight='bold')
    ax4.set_ylabel('实际标签')
    ax4.set_xlabel('预测标签')

    # 4. 雷达图
    ax5 = fig.add_subplot(2, 3, 5, projection='polar')
    categories = ['准确率', '精确率', '召回率', 'F1 分数', 'AUC-ROC']
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, (name, data) in enumerate(results.items()):
        values = [data['accuracy'], data['precision'], data['recall'],
                  data['f1_score'], data['auc_roc']]
        values += values[:1]
        ax5.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[i % len(colors)])
        ax5.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

    ax5.set_xticks(angles[:-1])
    ax5.set_xticklabels(categories, fontsize=9)
    ax5.set_ylim(0.95, 1.0)
    ax5.set_title('模型性能雷达图', fontsize=12, fontweight='bold', pad=20)
    ax5.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax5.grid(True)

    # 5. 错误率对比
    ax6 = fig.add_subplot(2, 3, 6)
    error_types = ['漏检率 (FNR)', '误报率 (FPR)']
    x = np.arange(len(error_types))
    width = 0.35

    for i, (name, data) in enumerate(results.items()):
        fnr = data['false_negative'] / (data['true_positive'] + data['false_negative']) * 100
        fpr = data['false_positive'] / (data['true_negative'] + data['false_positive']) * 100
        ax6.bar(x + i * width, [fnr, fpr], width, label=name)

    ax6.set_xlabel('错误类型')
    ax6.set_ylabel('错误率 (%)')
    ax6.set_title('错误率对比', fontsize=12, fontweight='bold')
    ax6.set_xticks(x + width / 2)
    ax6.set_xticklabels(error_types)
    ax6.legend()
    ax6.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存：{save_path}")
    plt.close()


def save_results_to_csv(results, save_dir):
    """将结果保存为 CSV 文件"""
    data = []
    for name, metrics in results.items():
        fnr = metrics['false_negative'] / (metrics['true_positive'] + metrics['false_negative']) * 100
        fpr = metrics['false_positive'] / (metrics['true_negative'] + metrics['false_positive']) * 100
        data.append({
            '模型': name,
            '准确率': f"{metrics['accuracy']:.6f}",
            '精确率': f"{metrics['precision']:.6f}",
            '召回率': f"{metrics['recall']:.6f}",
            'F1 分数': f"{metrics['f1_score']:.6f}",
            'AUC-ROC': f"{metrics['auc_roc']:.6f}",
            'TP': metrics['true_positive'],
            'FP': metrics['false_positive'],
            'TN': metrics['true_negative'],
            'FN': metrics['false_negative'],
            '漏检率 (%)': f"{fnr:.4f}",
            '误报率 (%)': f"{fpr:.4f}",
            '预测时间 (s)': f"{metrics['predict_time']:.4f}"
        })

    df = pd.DataFrame(data)
    save_path = os.path.join(save_dir, 'model_comparison_results.csv')
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"结果已保存：{save_path}")


def main():
    print("=" * 60)
    print("模型对比分析")
    print("=" * 60)

    # 加载数据
    X_val, y_val = load_data()
    if X_val is None:
        return

    # 加载模型
    models = load_models()
    if not models:
        print("错误：未找到任何模型文件")
        return

    # 评估模型
    results = evaluate_models(models, X_val, y_val)

    # 创建对比报告
    create_comparison_report(results)

    # 保存结果
    save_results_to_csv(results, RESULT_DIR)

    # 绘制图表
    plot_comparison_charts(results, RESULT_DIR)

    print(f"\n所有结果已保存至：{RESULT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
