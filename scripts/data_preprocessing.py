import os
import sys
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib

# --- 配置部分 ---
COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "extra_col"
]

CAT_COLS = ['protocol_type', 'service', 'flag']

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROC_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained_models')

for dir_path in [PROC_DATA_DIR, MODEL_DIR]:
    os.makedirs(dir_path, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def load_data(file_name):
    """加载原始 txt 数据"""
    file_path = os.path.join(RAW_DATA_DIR, file_name)
    if not os.path.exists(file_path):
        logger.error(f"文件不存在：{file_path}")
        return None
    logger.info(f"正在加载数据：{file_name}")

    df = pd.read_csv(file_path, names=COL_NAMES)
    logger.info(f"数据形状：{df.shape}")

    # 检查 label 列
    logger.info(f"label 列唯一值示例：{df['label'].astype(str).str.strip('.').unique()[:10]}")

    return df


def preprocess_data(df, is_train=True, scaler=None, encoder=None, imputer_num=None, imputer_cat=None):
    """数据预处理核心逻辑"""
    df = df.copy()

    # 1. 删除多余的最后一列
    if 'extra_col' in df.columns:
        df = df.drop(columns=['extra_col'])

    # 2. 清洗标签
    df['label'] = df['label'].astype(str).str.strip('.')
    df['label_binary'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)

    label_dist = df['label_binary'].value_counts()
    logger.info(f"标签分布：\n{label_dist}")

    if len(label_dist) < 2:
        logger.error("错误：标签只有 1 个类别！")
        raise ValueError("标签数据异常")

    y = df['label_binary'].values
    X = df.drop(columns=['label', 'label_binary'])

    # 3. 分离数值列和分类列
    num_cols = [col for col in X.columns if col not in CAT_COLS]
    cat_cols = CAT_COLS

    # 4. 强制转换数值列类型
    for col in num_cols:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    # 5. 缺失值处理
    if is_train:
        imputer_num = SimpleImputer(strategy='median')
        imputer_cat = SimpleImputer(strategy='most_frequent')
        X[num_cols] = imputer_num.fit_transform(X[num_cols])
        X[cat_cols] = imputer_cat.fit_transform(X[cat_cols])

        joblib.dump(imputer_num, os.path.join(MODEL_DIR, 'imputer_num.pkl'))
        joblib.dump(imputer_cat, os.path.join(MODEL_DIR, 'imputer_cat.pkl'))
    else:
        imputer_num = joblib.load(os.path.join(MODEL_DIR, 'imputer_num.pkl'))
        imputer_cat = joblib.load(os.path.join(MODEL_DIR, 'imputer_cat.pkl'))
        X[num_cols] = imputer_num.transform(X[num_cols])
        X[cat_cols] = imputer_cat.transform(X[cat_cols])

    # 6. One-Hot 编码 (关键修复：编码后保持 0/1，不标准化)
    if is_train:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        cat_encoded = encoder.fit_transform(X[cat_cols])
        joblib.dump(encoder, os.path.join(MODEL_DIR, 'ohe_encoder.pkl'))
    else:
        encoder = joblib.load(os.path.join(MODEL_DIR, 'ohe_encoder.pkl'))
        cat_encoded = encoder.transform(X[cat_cols])

    cat_encoded_df = pd.DataFrame(
        cat_encoded.astype(int),  # 确保是整数 0/1
        columns=encoder.get_feature_names_out(cat_cols)
    )

    # 7. 删除原始分类列
    X_num = X.drop(columns=cat_cols).reset_index(drop=True)

    # 8. 只标准化数值特征 (关键修复：One-Hot 特征不标准化)
    if is_train:
        scaler = StandardScaler()
        X_num_scaled = scaler.fit_transform(X_num)
        joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    else:
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        X_num_scaled = scaler.transform(X_num)

    X_num_scaled = pd.DataFrame(X_num_scaled, columns=X_num.columns)

    # 9. 合并：标准化后的数值特征 + 原始 One-Hot 特征 (0/1)
    X = pd.concat([X_num_scaled, cat_encoded_df], axis=1)

    # 10. 确保无缺失值
    X = X.fillna(0)

    logger.info(f"处理后数据形状：{X.shape}")
    logger.info(f"One-Hot 特征列数：{cat_encoded_df.shape[1]}")

    return X, y, scaler, encoder, imputer_num, imputer_cat


def main():
    logger.info("=== 开始数据预处理流程 ===")

    # 清理旧模型文件
    for f in os.listdir(MODEL_DIR):
        os.remove(os.path.join(MODEL_DIR, f))
    logger.info("已清理旧模型文件")

    # 1. 处理训练集
    df_train_raw = load_data('KDDTrain+.txt')
    if df_train_raw is not None:
        X_train_full, y_train_full, scaler, encoder, imputer_num, imputer_cat = preprocess_data(
            df_train_raw, is_train=True
        )

        logger.info(f"训练前标签分布 - 0: {np.sum(y_train_full == 0)}, 1: {np.sum(y_train_full == 1)}")

        # 划分 Train (85%) 和 Val (15%)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full,
            test_size=0.15,
            random_state=42,
            stratify=y_train_full
        )

        logger.info(f"划分后 - 训练集：{X_train.shape}, 验证集：{X_val.shape}")
        logger.info(f"训练集标签 - 0: {np.sum(y_train == 0)}, 1: {np.sum(y_train == 1)}")
        logger.info(f"验证集标签 - 0: {np.sum(y_val == 0)}, 1: {np.sum(y_val == 1)}")

        if len(np.unique(y_train)) < 2:
            logger.error("错误：训练集只有一个类别！")
            return

        # SMOTE 过采样
        logger.info("正在应用 SMOTE 过采样...")
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        logger.info(f"SMOTE 后标签 - 0: {np.sum(y_train_res == 0)}, 1: {np.sum(y_train_res == 1)}")

        # 保存 (关键修复：确保标签列正确保存)
        train_df = X_train_res.copy()
        train_df['label'] = y_train_res.astype(int)
        train_df.to_csv(os.path.join(PROC_DATA_DIR, 'train_preprocessed.csv'), index=False)

        val_df = X_val.copy()
        val_df['label'] = y_val.astype(int)  # 关键修复
        val_df.to_csv(os.path.join(PROC_DATA_DIR, 'val_preprocessed.csv'), index=False)

        logger.info(f"✓ 训练集保存：{train_df.shape}, 验证集保存：{val_df.shape}")

    # 2. 处理测试集
    df_test_raw = load_data('KDDTest+.txt')
    if df_test_raw is not None:
        X_test, y_test, _, _, _, _ = preprocess_data(df_test_raw, is_train=False)

        test_df = X_test.copy()
        test_df['label'] = y_test.astype(int)
        test_df.to_csv(os.path.join(PROC_DATA_DIR, 'test_preprocessed.csv'), index=False)

        logger.info(f"✓ 测试集保存：{test_df.shape}")

    logger.info("=== 预处理流程结束 ===")


if __name__ == "__main__":
    main()
