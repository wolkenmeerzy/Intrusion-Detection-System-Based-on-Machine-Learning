from flask import Flask, render_template, jsonify
import threading
import os
import sys
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from scapy.layers.inet import IP, TCP
from scapy.sendrecv import sniff

app = Flask(__name__)

# ================= 配置部分 =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained_models')

# 模型文件路径
MODEL_PATH = os.path.join(MODEL_DIR, 'xgboost_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
ENCODER_PATH = os.path.join(MODEL_DIR, 'ohe_encoder.pkl')
IMPUTER_NUM_PATH = os.path.join(MODEL_DIR, 'imputer_num.pkl')
IMPUTER_CAT_PATH = os.path.join(MODEL_DIR, 'imputer_cat.pkl')

# 定义特征列名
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

CAT_COLS = ['protocol_type', 'service', 'flag']
NUM_COLS = [col for col in FEATURE_COLUMNS if col not in CAT_COLS]

# 全局变量存储检测结果
detection_results = []
max_results = 100  # 最多保留100条记录

# 统计数据
stats = {
    'total_packets': 0,
    'normal_count': 0,
    'attack_count': 0,
}

# 检测器类
class IntrusionDetector:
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
        features = {}
        
        for col in FEATURE_COLUMNS:
            if col in CAT_COLS:
                features[col] = 'other'
            else:
                features[col] = 0.0
        
        if IP in packet:
            features['src_bytes'] = len(packet)
            features['dst_bytes'] = len(packet)
            
            if packet[IP].proto == 6:
                features['protocol_type'] = 'tcp'
            elif packet[IP].proto == 17:
                features['protocol_type'] = 'udp'
            elif packet[IP].proto == 1:
                features['protocol_type'] = 'icmp'
            else:
                features['protocol_type'] = 'other'
            
            if TCP in packet:
                flags = packet[TCP].flags
                features['urgent'] = 1 if 'U' in str(flags) else 0
            
            features['count'] = 1
            features['srv_count'] = 1
            features['dst_host_count'] = 1
        else:
            features['protocol_type'] = 'other'
            features['service'] = 'other'
            features['flag'] = 'other'
        
        df = pd.DataFrame([features])
        return df[FEATURE_COLUMNS]

    def preprocess(self, raw_df):
        try:
            num_data = raw_df[NUM_COLS].copy()
            cat_data = raw_df[CAT_COLS].copy()
            
            cat_data = cat_data.astype(str)
            num_imputed = self.imputer_num.transform(num_data)
            
            try:
                cat_transformed = self.ohe_encoder.transform(cat_data)
                if hasattr(cat_transformed, 'toarray'):
                    cat_array = cat_transformed.toarray()
                else:
                    cat_array = cat_transformed
            except Exception as e:
                print(f"⚠️ 编码警告: {e}")
                return None
            
            num_imputed_df = pd.DataFrame(num_imputed, columns=NUM_COLS)
            num_scaled = self.scaler.transform(num_imputed_df)
            
            final_features = np.hstack((num_scaled, cat_array))
            return final_features
        except Exception as e:
            print(f"❌ 预处理错误: {e}")
            return None

    def detect(self, packet):
        try:
            raw_features_df = self.extract_features_from_packet(packet)
            if raw_features_df is None:
                return
            
            processed_features = self.preprocess(raw_features_df)
            if processed_features is None:
                return
            
            prediction = self.model.predict(processed_features)[0]
            probability = self.model.predict_proba(processed_features)[0]
            
            is_attack = prediction == 1
            confidence = float(probability[1] if is_attack else probability[0])
            
            src_ip = packet[IP].src if IP in packet else "N/A"
            dst_ip = packet[IP].dst if IP in packet else "N/A"
            proto = packet[IP].proto if IP in packet else "N/A"
            
            result = {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'src_ip': src_ip,
                'dst_ip': dst_ip,
                'protocol': str(proto),
                'is_attack': bool(is_attack),
                'confidence': confidence,
                'status': '攻击检测!' if is_attack else '正常流量'
            }
            
            add_detection_result(result)
            
            status_icon = "🚨" if is_attack else "✅"
            color_code = "\033[91m" if is_attack else "\033[92m"
            reset_code = "\033[0m"
            print(f"[{result['timestamp']}] {color_code}{status_icon} {result['status']}{reset_code} | "
                  f"源: {src_ip:<15} -> 目标: {dst_ip:<15} | 协议: {proto} | 置信度: {confidence:.4f}")
        
        except Exception as e:
            print(f"❌ 检测错误: {e}")


def add_detection_result(result):
    """添加检测结果"""
    global stats
    
    result['id'] = stats['total_packets']
    detection_results.append(result)
    
    if len(detection_results) > max_results:
        detection_results.pop(0)
    
    stats['total_packets'] += 1
    if result['is_attack']:
        stats['attack_count'] += 1
    else:
        stats['normal_count'] += 1


def start_sniffing(detector):
    """启动抓包线程"""
    try:
        print("\n📡 开始抓包检测...")
        print("💡 提示: 正在监听所有网络接口")
        # 添加 filter 提高性能，监听所有常见协议
        sniff(prn=detector.detect, store=0, count=0, filter="ip")
    except PermissionError:
        print("❌ 权限不足：请以管理员身份运行此脚本（特别是 Windows 下使用 Scapy）。")
    except Exception as e:
        print(f"❌ 抓包错误: {e}")


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/api/stats')
def get_stats():
    return jsonify(stats)


@app.route('/api/results')
def get_results():
    return jsonify(detection_results[-50:])


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 基于 XGBoost 的实时入侵检测系统启动")
    print("🌐 Web界面: http://localhost:5000")
    print("=" * 60)
    
    # 初始化检测器
    detector = IntrusionDetector()
    
    # 在后台线程启动抓包
    sniff_thread = threading.Thread(target=start_sniffing, args=(detector,), daemon=True)
    sniff_thread.start()
    
    # 启动Flask应用
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
