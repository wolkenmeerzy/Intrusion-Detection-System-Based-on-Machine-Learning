import os
import sys
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from scapy.layers.inet import IP, TCP
from scapy.sendrecv import sniff


# ================= 配置部分 =================
# 请根据你的实际目录结构调整路径
# 假设当前脚本在 D:\biyesheji\scripts\ 下
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained_models')

# 模型文件路径
MODEL_PATH = os.path.join(MODEL_DIR, 'xgboost_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
ENCODER_PATH = os.path.join(MODEL_DIR, 'ohe_encoder.pkl')
IMPUTER_NUM_PATH = os.path.join(MODEL_DIR, 'imputer_num.pkl')
IMPUTER_CAT_PATH = os.path.join(MODEL_DIR, 'imputer_cat.pkl')

# 定义特征列名 (必须与训练时的列名和顺序完全一致！)
# 这里列出了 KDD Cup 99 的标准41个特征，如果你的训练数据有增减，请在此同步修改
FEATURE_COLUMNS = [
'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
]

# 分类特征列 (用于One-Hot编码)
CAT_COLS = ['protocol_type', 'service', 'flag']
# 数值特征列 (用于填充和缩放)
NUM_COLS = [col for col in FEATURE_COLUMNS if col not in CAT_COLS]


class RealtimeIntrusionDetector:
    def __init__(self):
        print(f"🔄 正在加载 XGBoost 模型和预处理组件...")
        try:
            self.model = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            self.ohe_encoder = joblib.load(ENCODER_PATH)
            self.imputer_num = joblib.load(IMPUTER_NUM_PATH)
            self.imputer_cat = joblib.load(IMPUTER_CAT_PATH)
            print("✅ 所有组件加载成功！准备就绪。")
        except FileNotFoundError as e:
            print(f"❌ 错误：找不到模型文件 - {e}")
            print(f"请检查路径: {MODEL_DIR}")
            sys.exit(1)

    def extract_features_from_packet(self, packet):
        """
        从原始数据包中提取特征。
        注意：实时流量是单包，而KDD特征是连接统计。
        这里采用"单包近似法"：将单包特征映射到统计特征上，
        或者填充默认值（这是毕设演示的常用简化方案）。
        """
        features = {}
    
        # 初始化所有特征为默认值
        for col in FEATURE_COLUMNS:
            if col in CAT_COLS:
                features[col] = 'other'  # 分类特征默认为字符串
            else:
                features[col] = 0.0  # 数值特征默认为浮点数
    
        if IP in packet:
            # 1. 基础映射
            features['src_bytes'] = len(packet)
            features['dst_bytes'] = len(packet)  # 假设请求包大小近似响应包
    
            # 2. 协议类型映射 (KDD标准映射: tcp, udp, icmp)
            if packet[IP].proto == 6:
                features['protocol_type'] = 'tcp'
            elif packet[IP].proto == 17:
                features['protocol_type'] = 'udp'
            elif packet[IP].proto == 1:
                features['protocol_type'] = 'icmp'
            else:
                features['protocol_type'] = 'other'
    
            # 3. 标志位 (简化处理，仅检查TCP)
            if TCP in packet:
                flags = packet[TCP].flags
                features['urgent'] = 1 if 'U' in str(flags) else 0
                # 这里可以解析更多标志位如 SYN, ACK 等
    
            # 4. 统计特征模拟 (关键难点)
            # 真实的 count, srv_count 需要滑动窗口统计。
            # 演示模式下，我们将包大小或固定值填入，或者依赖模型对缺失值的鲁棒性。
            features['count'] = 1
            features['srv_count'] = 1
            features['dst_host_count'] = 1
    
        else:
            # 非IP包（如ARP），标记为其他或直接忽略
            features['protocol_type'] = 'other'
            features['service'] = 'other'
            features['flag'] = 'other'
    
        # 转换为 DataFrame，保持列顺序
        df = pd.DataFrame([features])
        return df[FEATURE_COLUMNS]

    def preprocess(self, raw_df):
        """
        严格复现训练时的预处理流水线
        关键：先标准化数值特征，再与One-Hot编码的分类特征拼接
        """
        try:
            # 1. 分离数值和分类特征
            num_data = raw_df[NUM_COLS].copy()
            cat_data = raw_df[CAT_COLS].copy()
            
            # 2. 确保分类特征是字符串类型
            cat_data = cat_data.astype(str)

            # 3. 数值特征填充 (如果有缺失)
            num_imputed = self.imputer_num.transform(num_data)

            # 4. 分类特征 One-Hot 编码
            # 注意：handle_unknown='ignore' 在训练保存时应设置，否则遇到新类别会报错
            try:
                cat_transformed = self.ohe_encoder.transform(cat_data)
                # 兼容处理：可能是稀疏矩阵或numpy数组
                if hasattr(cat_transformed, 'toarray'):
                    cat_array = cat_transformed.toarray()
                else:
                    cat_array = cat_transformed  # 已经是numpy数组
            except Exception as e:
                print(f"⚠️ 编码警告: {e}")
                import traceback
                traceback.print_exc()
                return None

            # 5. 【关键修复】只标准化数值特征（不是全部特征！）
            # 为消除警告，将 numpy 数组转回 DataFrame，保留特征名
            num_imputed_df = pd.DataFrame(num_imputed, columns=NUM_COLS)
            num_scaled = self.scaler.transform(num_imputed_df)

            # 6. 特征拼接：标准化后的数值特征 + One-Hot编码的分类特征
            final_features = np.hstack((num_scaled, cat_array))

            return final_features

        except Exception as e:
            print(f"❌ 预处理错误: {e}")
            import traceback
            traceback.print_exc()
            return None

    def detect(self, packet):
        # 1. 特征提取
        raw_features_df = self.extract_features_from_packet(packet)
        if raw_features_df is None:
            return

        # 2. 预处理
        processed_features = self.preprocess(raw_features_df)
        if processed_features is None:
            return

        # 3. XGBoost 推理
        prediction = self.model.predict(processed_features)[0]
        probability = self.model.predict_proba(processed_features)[0]

        # 假设标签：0=正常，1=攻击
        is_attack = prediction == 1
        # 获取预测类别的置信度
        confidence = probability[1] if is_attack else probability[0]

        # 4. 输出与告警
        self.log_result(packet, is_attack, confidence)

    def log_result(self, packet, is_attack, confidence):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 提取IP信息
        src_ip = packet[IP].src if IP in packet else "N/A"
        dst_ip = packet[IP].dst if IP in packet else "N/A"
        proto = packet[IP].proto if IP in packet else "N/A"

        status = "🚨 攻击检测!" if is_attack else "✅ 正常流量"
        # 终端颜色代码
        color_code = "\033[91m" if is_attack else "\033[92m"  # 红色或绿色
        reset_code = "\033[0m"

        log_msg = f"[{timestamp}] {color_code}{status}{reset_code} | 源: {src_ip:<15} -> 目标: {dst_ip:<15} | 协议: {proto} | 置信度: {confidence:.4f}"
        print(log_msg)

        # 可选：写入日志文件
        # log_dir = os.path.join(BASE_DIR, 'logs')
        # os.makedirs(log_dir, exist_ok=True)
        # with open(os.path.join(log_dir, 'detection_log.txt'), 'a', encoding='utf-8') as f:
        #     f.write(f"{timestamp}, {src_ip}, {dst_ip}, {is_attack}, {confidence:.4f}\n")


# ================= 主程序入口 =================
if __name__ == "__main__":
    print("=" * 50)
    print("🚀 基于 XGBoost 的实时入侵检测系统启动")
    print("=" * 50)

    detector = RealtimeIntrusionDetector()

    # 开始抓包
    # filter 参数可以设置 BPF 过滤器，例如 "tcp" 或 "port 80"
    # store=0 表示不占用内存存储包，prn 是回调函数
    try:
        # 注意：在 Windows 上可能需要管理员权限
        # count=0 表示无限循环抓包
        sniff(prn=detector.detect, store=0, count=0)
    except PermissionError:
        print("❌ 权限不足：请以管理员身份运行此脚本（特别是 Windows 下使用 Scapy）。")
    except KeyboardInterrupt:
        print("\n🛑 检测系统已停止。")