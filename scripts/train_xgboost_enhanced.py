"""
增强版 XGBoost 训练脚本
高级策略：
1. 代价敏感学习 (scale_pos_weight + 样本权重)
2. 焦点损失 (Focal Loss) 风格的样本加权
3. 阈值优化
"""
import logging
import os
import warnings
import joblib
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_auc_score, f1_score, precision_recall_curve, roc_curve,
    precision_score, recall_score
)
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# --- 配置部分 ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'enhanced_models')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'xgb_enhanced')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_data():
    """加载预处理后的训练集和验证集"""
    train_path = os.path.join(PROC_DATA_DIR, 'train_preprocessed.csv')
    val_path = os.path.join(PROC_DATA_DIR, 'val_preprocessed.csv')

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        logger.error("未找到预处理后的数据文件。")
        return None, None

    logger.info("正在加载数据...")
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    y_train = df_train['label'].values
    X_train = df_train.drop(columns=['label']).values

    y_val = df_val['label'].values
    X_val = df_val.drop(columns=['label']).values

    logger.info(f"训练集：{X_train.shape}, 验证集：{X_val.shape}")

    train_neg = np.sum(y_train == 0)
    train_pos = np.sum(y_train == 1)
    logger.info(f"训练集类别分布 - 正常：{train_neg}, 攻击：{train_pos}, 比例：{train_neg/train_pos:.2f}")

    return (X_train, y_train), (X_val, y_val)


def compute_scale_pos_weight(y_train):
    """计算 scale_pos_weight 参数"""
    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    logger.info(f"scale_pos_weight: {scale_pos_weight:.4f}")
    return scale_pos_weight


def compute_cost_sensitive_weight(y_train):
    """基于类别频率的代价敏感权重"""
    n_samples = len(y_train)
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)

    weight_neg = n_samples / (2 * n_neg)
    weight_pos = n_samples / (2 * n_pos)

    logger.info(f"代价敏感权重 - 正常类：{weight_neg:.4f}, 攻击类：{weight_pos:.4f}")
    return np.where(y_train == 0, weight_neg, weight_pos)


def compute_focal_weight(y_train, gamma=2.0, alpha=0.25):
    """焦点损失风格的样本权重"""
    n_samples = len(y_train)
    n_pos = np.sum(y_train == 1)
    n_neg = n_samples - n_pos

    p_pos = n_pos / n_samples
    p_neg = n_neg / n_samples

    weight_pos = alpha * ((1 - p_pos) ** gamma)
    weight_neg = (1 - alpha) * ((1 - p_neg) ** gamma)

    sample_weights = np.where(y_train == 1, weight_pos / p_pos, weight_neg / p_neg)
    sample_weights = sample_weights / sample_weights.mean() * n_samples

    logger.info(f"Focal 权重 - 正常类均值：{sample_weights[y_train == 0].mean():.4f}, "
                f"攻击类均值：{sample_weights[y_train == 1].mean():.4f}")

    return sample_weights


def find_optimal_threshold(y_val, y_proba, metric='f1'):
    """寻找最优分类阈值"""
    precision, recall, thresholds = precision_recall_curve(y_val, y_proba)

    if metric == 'f1':
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    elif metric == 'youden':
        fpr, tpr, thresholds = roc_curve(y_val, y_proba)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    else:
        best_threshold = 0.5

    logger.info(f"最优阈值 ({metric}): {best_threshold:.4f}")
    return best_threshold


def evaluate_and_save(model, X_val, y_val, model_name, save_path, threshold=0.5):
    """评估模型并保存"""
    logger.info(f"\n--- 评估 {model_name} (阈值={threshold:.3f}) ---")

    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    acc = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_proba)

    logger.info(f"{model_name} 准确率：{acc:.4f}")
    logger.info(f"{model_name} 精确率：{precision:.4f}")
    logger.info(f"{model_name} 召回率：{recall:.4f}")
    logger.info(f"{model_name} F1 分数：{f1:.4f}")
    logger.info(f"{model_name} AUC: {auc:.4f}")

    cm = confusion_matrix(y_val, y_pred)
    logger.info("混淆矩阵:\n" + str(cm))

    tn, fp, fn, tp = cm.ravel()
    fnr = fn / (fn + tp) * 100
    fpr = fp / (fp + tn) * 100
    logger.info(f"漏检率 (FNR): {fnr:.2f}%, 误报率 (FPR): {fpr:.2f}%")

    model_data = {'model': model, 'threshold': threshold}
    joblib.dump(model_data, save_path)
    logger.info(f"✓ 模型已保存至：{save_path}")

    return {'accuracy': acc, 'precision': precision, 'recall': recall,
            'f1': f1, 'auc': auc, 'fnr': fnr, 'fpr': fpr}


def plot_strategy_comparison(results, save_path):
    """绘制策略对比图"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    strategies = list(results.keys())
    metrics = ['f1', 'recall', 'accuracy', 'auc', 'fnr', 'fpr']
    titles = ['F1 分数', '召回率', '准确率', 'AUC', '漏检率 (FNR)', '误报率 (FPR)']
    colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 3, idx % 3]
        x = np.arange(len(strategies))
        values = [results[s][metric] for s in strategies]

        bars = ax.bar(x, values, color=colors)
        if metric in ['fnr', 'fpr']:
            ax.set_ylabel('错误率 (%)')
        else:
            ax.set_ylabel('分数')
            ax.set_ylim(0.95, 1.0)

        ax.set_xlabel('策略')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                   f'{val:.4f}' if metric not in ['fnr', 'fpr'] else f'{val:.2f}%',
                   ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"对比图已保存：{save_path}")


def main():
    logger.info("=" * 60)
    logger.info("增强版 XGBoost 训练")
    logger.info("=" * 60)

    train_data, val_data = load_data()
    if train_data is None:
        return

    X_train, y_train = train_data
    X_val, y_val = val_data

    base_params = {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'eval_metric': 'logloss',
        'n_jobs': -1
    }

    results = {}

    # 策略 1: 基础模型 (scale_pos_weight=1, 数据已平衡)
    logger.info("\n【策略 1】基础模型")
    scale_pos_weight = compute_scale_pos_weight(y_train)
    model_base = XGBClassifier(**{**base_params, 'scale_pos_weight': scale_pos_weight})
    model_base.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    results['Base'] = evaluate_and_save(
        model_base, X_val, y_val, "Base-XGB",
        os.path.join(MODEL_DIR, 'xgb_base_enhanced.pkl')
    )

    # 策略 2: 代价敏感样本权重
    logger.info("\n【策略 2】代价敏感样本权重")
    cost_weights = compute_cost_sensitive_weight(y_train)
    model_cs = XGBClassifier(**base_params)
    model_cs.fit(X_train, y_train, sample_weight=cost_weights,
                 eval_set=[(X_val, y_val)], verbose=False)
    results['Cost-Sensitive'] = evaluate_and_save(
        model_cs, X_val, y_val, "CS-XGB",
        os.path.join(MODEL_DIR, 'xgb_cs_enhanced.pkl')
    )

    # 策略 3: Focal Loss 样本权重
    logger.info("\n【策略 3】Focal Loss 样本权重")
    focal_weights = compute_focal_weight(y_train, gamma=2.0, alpha=0.25)
    model_focal = XGBClassifier(**base_params)
    model_focal.fit(X_train, y_train, sample_weight=focal_weights,
                    eval_set=[(X_val, y_val)], verbose=False)
    results['Focal'] = evaluate_and_save(
        model_focal, X_val, y_val, "Focal-XGB",
        os.path.join(MODEL_DIR, 'xgb_focal_enhanced.pkl')
    )

    # 策略 4: 阈值优化 (F1)
    logger.info("\n【策略 4】阈值优化 (基于 F1)")
    y_proba_base = model_base.predict_proba(X_val)[:, 1]
    threshold_f1 = find_optimal_threshold(y_val, y_proba_base, metric='f1')
    results['Threshold-F1'] = evaluate_and_save(
        model_base, X_val, y_val, "Thresh-F1-XGB",
        os.path.join(MODEL_DIR, 'xgb_thresh_f1_enhanced.pkl'),
        threshold=threshold_f1
    )

    # 策略 5: 阈值优化 (Youden)
    logger.info("\n【策略 5】阈值优化 (基于 Youden 指数)")
    threshold_youden = find_optimal_threshold(y_val, y_proba_base, metric='youden')
    results['Threshold-Youden'] = evaluate_and_save(
        model_base, X_val, y_val, "Thresh-Youden-XGB",
        os.path.join(MODEL_DIR, 'xgb_thresh_youden_enhanced.pkl'),
        threshold=threshold_youden
    )

    # 汇总对比
    logger.info("\n" + "=" * 60)
    logger.info("策略对比汇总")
    logger.info("=" * 60)

    print("\n" + "-" * 90)
    print(f"{'策略':<18} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1':<10} {'AUC':<10} {'FNR(%)':<10} {'FPR(%)':<10}")
    print("-" * 90)

    for strategy, metrics in results.items():
        print(f"{strategy:<18} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} "
              f"{metrics['recall']:<10.4f} {metrics['f1']:<10.4f} {metrics['auc']:<10.4f} "
              f"{metrics['fnr']:<10.2f} {metrics['fpr']:<10.2f}")

    # 绘制对比图
    plot_path = os.path.join(RESULT_DIR, 'xgb_strategy_comparison.png')
    plot_strategy_comparison(results, plot_path)

    # 最佳策略
    best_f1 = max(results.items(), key=lambda x: x[1]['f1'])
    best_recall = max(results.items(), key=lambda x: x[1]['recall'])
    lowest_fnr = min(results.items(), key=lambda x: x[1]['fnr'])

    logger.info(f"\n最佳 F1 策略：{best_f1[0]} (F1={best_f1[1]['f1']:.4f})")
    logger.info(f"最佳召回率策略：{best_recall[0]} (Recall={best_recall[1]['recall']:.4f})")
    logger.info(f"最低漏检率策略：{lowest_fnr[0]} (FNR={lowest_fnr[1]['fnr']:.2f}%)")

    logger.info("\n所有结果已保存至：" + RESULT_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
