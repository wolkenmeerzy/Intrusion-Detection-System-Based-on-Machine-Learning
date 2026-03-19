import logging
import os
import warnings
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, f1_score

warnings.filterwarnings('ignore')

# --- 配置部分 ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained_models')

os.makedirs(MODEL_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def load_data():
    """加载预处理后的训练集和验证集"""
    train_path = os.path.join(PROC_DATA_DIR, 'train_preprocessed.csv')
    val_path = os.path.join(PROC_DATA_DIR, 'val_preprocessed.csv')

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        logger.error("未找到预处理后的数据文件。请先运行数据预处理脚本。")
        return None, None

    logger.info("正在加载数据...")
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    y_train = df_train['label'].values
    X_train = df_train.drop(columns=['label']).values

    y_val = df_val['label'].values
    X_val = df_val.drop(columns=['label']).values

    logger.info(f"训练集: {X_train.shape}, 验证集: {X_val.shape}")
    return (X_train, y_train), (X_val, y_val)


def evaluate_and_save(model, X_val, y_val, model_name, save_path):
    """评估模型并保存"""
    logger.info(f"\n--- 评估 {model_name} ---")

    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_proba)

    logger.info(f"{model_name} 准确率: {acc:.4f}")
    logger.info(f"{model_name} F1 分数: {f1:.4f}")
    logger.info(f"{model_name} AUC: {auc:.4f}")

    logger.info("分类报告:\n" + classification_report(y_val, y_pred, target_names=['Normal', 'Attack']))
    logger.info("混淆矩阵:\n" + str(confusion_matrix(y_val, y_pred)))

    # 保存模型
    joblib.dump(model, save_path)
    logger.info(f"✓ 模型已保存至: {save_path}")


def main():
    logger.info("=== 开始训练随机森林模型 ===")

    train_data, val_data = load_data()
    if train_data is None:
        return

    X_train, y_train = train_data
    X_val, y_val = val_data

    # 定义随机森林参数
    # class_weight='balanced' 是关键，用于自动处理入侵检测中的数据不平衡
    rf_params = {
        'n_estimators': 100,  # 树的数量
        'max_depth': 15,  # 最大深度，防止过拟合
        'min_samples_split': 5,  # 内部节点再划分所需最小样本数
        'min_samples_leaf': 2,  # 叶子节点最小样本数
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1  # 使用所有CPU核心加速
    }

    logger.info(f"模型参数: {rf_params}")
    rf_model = RandomForestClassifier(**rf_params)

    logger.info("正在拟合模型...")
    rf_model.fit(X_train, y_train)

    save_path = os.path.join(MODEL_DIR, 'random_forest_model.pkl')
    evaluate_and_save(rf_model, X_val, y_val, "Random Forest", save_path)

    logger.info("=== 随机森林训练结束 ===")


if __name__ == "__main__":
    main()