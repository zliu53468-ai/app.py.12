import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam
import joblib # 用於保存/加載 sklearn 模型
import os # 用於文件路徑操作

app = Flask(__name__)
CORS(app)

# 模型保存路徑
MODEL_DIR = 'models'
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

class AdvancedBaccaratModel:
    def __init__(self, window_size=10):  
        self.window_size = window_size
        self.history = []
        self.le = LabelEncoder()
        self.le.fit(["庄", "闲", "和"])
        
        self.models = {
            'xgb': XGBClassifier(n_estimators=200, random_state=42, max_depth=6),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'lstm': None, # LSTM 模型初始化為 None，等待加載或構建
            'cnn': None   # CNN 模型初始化為 None，等待加載或構建
        }
        
        self.model_weights = {
            'xgb': 0.35,          
            'random_forest': 0.25, 
            'lstm': 0.25,         
            'cnn': 0.15           
        }
        self.is_trained = False
        self._load_models() # 在初始化時嘗試加載模型

    def _build_lstm_model(self):
        """構建 LSTM 模型"""
        model = Sequential([
            LSTM(64, input_shape=(self.window_size, 1), return_sequences=True),
            Dropout(0.3),
            LSTM(32),
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(3, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
        return model

    def _build_cnn_model(self):
        """構建 CNN 模型"""
        model = Sequential([
            Conv1D(32, 3, activation='relu', input_shape=(self.window_size, 1)), 
            MaxPooling1D(2),
            Conv1D(64, 2, activation='relu'), 
            Flatten(),
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(3, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
        return model

    def _save_models(self):
        """保存所有訓練好的模型"""
        try:
            joblib.dump(self.models['xgb'], os.path.join(MODEL_DIR, 'xgb_model.pkl'))
            joblib.dump(self.models['random_forest'], os.path.join(MODEL_DIR, 'rf_model.pkl'))
            self.models['lstm'].save(os.path.join(MODEL_DIR, 'lstm_model.h5'))
            self.models['cnn'].save(os.path.join(MODEL_DIR, 'cnn_model.h5'))
            print("所有模型已保存。")
        except Exception as e:
            print(f"保存模型失敗: {e}")

    def _load_models(self):
        """加載已保存的模型"""
        try:
            self.models['xgb'] = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
            self.models['random_forest'] = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))
            self.models['lstm'] = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'lstm_model.h5'))
            self.models['cnn'] = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'cnn_model.h5'))
            self.is_trained = True
            print("所有模型已加載。")
        except Exception as e:
            print(f"加載模型失敗，將進行初始訓練: {e}")
            # 如果加載失敗，則構建新模型
            self.models['lstm'] = self._build_lstm_model()
            self.models['cnn'] = self._build_cnn_model()
            self.is_trained = False

    def _create_features(self, data):
        """將歷史數據轉為特徵向量和標籤"""
        X, y = [], []
        if len(data) < self.window_size + 1:
            return np.array([]), np.array([])
            
        for i in range(len(data) - self.window_size):
            features = data[i:i+self.window_size]
            label = data[i+self.window_size]
            X.append(features)
            y.append(label)
        
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    def _prepare_deep_learning_data(self, X):
        """為深度學習模型準備數據"""
        if X.ndim == 2: 
            return X.reshape(X.shape[0], X.shape[1], 1)
        elif X.ndim == 1: 
            return X.reshape(1, X.shape[0], 1)
        return X

    def train_models_with_history(self, history_data):
        """
        獨立的訓練方法，由 /retrain 路由呼叫
        history_data 是前端傳過來的完整歷史數據
        """
        try:
            if not history_data:
                print("訓練請求：無歷史數據可訓練。")
                self.is_trained = False
                return "無數據可訓練"

            # 轉換並更新模型內部歷史
            clean_history = [item for item in history_data if item in self.le.classes_]
            if not clean_history:
                print("訓練請求：歷史數據中無有效標籤。")
                self.is_trained = False
                return "歷史數據無有效標籤"

            numeric_history = self.le.transform(clean_history).tolist()
            self.history = numeric_history # 清空舊歷史，用新歷史訓練

            if len(self.history) < self.window_size * 3:
                print(f"訓練請求：歷史數據 ({len(self.history)}) 不足 {self.window_size * 3} 進行訓練。")
                self.is_trained = False
                return "數據量不足以訓練"
            
            X, y = self._create_features(self.history)
            
            if len(X) <= 10 or len(y) <= 10:  
                print("訓練請求：訓練樣本過少，無法訓練模型。")
                self.is_trained = False
                return "訓練樣本過少"

            y_int = y.astype(int) 

            # 訓練傳統機器學習模型
            print("開始訓練 XGBoost 和 Random Forest 模型...")
            self.models['xgb'].fit(X, y_int) 
            self.models['random_forest'].fit(X, y_int) 
            
            # 訓練深度學習模型
            X_dl = self._prepare_deep_learning_data(X)
            print("開始訓練深度學習模型 (LSTM, CNN)...")
            # 訓練 epochs 數量可以調整
            self.models['lstm'].fit(X_dl, y_int, epochs=50, batch_size=16, verbose=0)
            self.models['cnn'].fit(X_dl, y_int, epochs=50, batch_size=16, verbose=0)
            
            self.is_trained = True
            self._save_models() # 訓練完成後保存模型
            print("所有模型訓練完成並已保存！")
            return "訓練完成"
                
        except Exception as e:
            print(f"訓練過程中發生錯誤: {e}")
            self.is_trained = False
            return f"訓練失敗: {str(e)}"

    def predict(self):
        try:
            # 預測時不需要再次執行 fit，只使用當前 history 進行預測
            if not self.history or not self.is_trained or len(self.history) < self.window_size:
                if not self.history:
                    return "庄", 0.5, False 
                
                # 如果模型未訓練或歷史數據不足預測窗口，則回退到簡單統計
                counts = np.bincount(self.history, minlength=len(self.le.classes_))
                prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
                confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
                return self.le.inverse_transform([prediction_num])[0], float(confidence), False

            current_sequence = np.array(self.history[-self.window_size:], dtype=np.float32)
            recent_features_ml = current_sequence.reshape(1, -1) 
            recent_features_dl = current_sequence.reshape(1, self.window_size, 1)
            
            all_probs = []
            
            # 獲取所有模型的機率預測
            xgb_proba = self.models['xgb'].predict_proba(recent_features_ml)[0]
            rf_proba = self.models['random_forest'].predict_proba(recent_features_ml)[0]
            lstm_proba = self.models['lstm'].predict(recent_features_dl, verbose=0)[0]
            cnn_proba = self.models['cnn'].predict(recent_features_dl, verbose=0)[0]
            
            all_probs = [xgb_proba, rf_proba, lstm_proba, cnn_proba]
            
            # 加權平均所有模型的機率
            final_weighted_probs = np.zeros(len(self.le.classes_))
            total_weight = 0 
            model_names = ['xgb', 'random_forest', 'lstm', 'cnn'] 
            
            for i, prob_array in enumerate(all_probs):
                weight = self.model_weights.get(model_names[i], 0)
                final_weighted_probs += prob_array * weight
                total_weight += weight 
            
            if total_weight == 0: 
                print("加權總和為零，回退到簡單統計。")
                counts = np.bincount(self.history, minlength=len(self.le.classes_))
                prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
                confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
                return self.le.inverse_transform([prediction_num])[0], float(confidence), False
            
            final_weighted_probs /= total_weight 
            
            final_prediction_num = np.argmax(final_weighted_probs)
            final_confidence = final_weighted_probs[final_prediction_num]
            
            return self.le.inverse_transform([final_prediction_num])[0], float(final_confidence), True
            
        except Exception as e:
            print(f"預測錯誤或回退錯誤: {e}")
            if not self.history:
                return "庄", 0.5, False 
            
            counts = np.bincount(self.history, minlength=len(self.le.classes_))
            prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
            confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
            return self.le.inverse_transform([prediction_num])[0], float(confidence), False

# 創建模型實例
model = AdvancedBaccaratModel()

@app.route('/')
def home():
    return "高級百家樂AI預測服務已啟動！"

@app.route('/predict', methods=['POST'])
def predict_baccarat():
    data = request.json
    if not data or 'history' not in data:
        return jsonify({"error": "請提供 'history' 列表"}), 400
    
    game_history = data['history']
    
    # 在這裡，只更新模型的歷史數據，不觸發完整訓練
    # 完整訓練將由 /retrain 路由控制
    model.history.extend(model.le.transform([item for item in game_history if item in model.le.classes_]).tolist())
    
    # 進行預測
    prediction, confidence, is_trained = model.predict()
    
    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "is_trained": is_trained,
        "model_type": "集成學習（XGBoost+RandomForest+LSTM+CNN）"
    })
    
@app.route('/retrain', methods=['POST'])
def retrain_models():
    """
    用於觸發模型重新訓練的路由
    """
    data = request.json
    game_history = data.get('current_history', []) # 從前端獲取最新的歷史數據
    
    print("收到重新訓練請求...")
    train_status = model.train_models_with_history(game_history)
    
    return jsonify({"message": train_status, "is_trained": model.is_trained})

if __name__ == '__main__':
    # 在本地運行時使用，部署時由 Gunicorn 處理
    app.run(host='0.0.0.0', port=5000)
