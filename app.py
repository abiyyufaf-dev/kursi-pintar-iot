import joblib  # Memperbaiki import joblib agar model .pkl bisa terbaca
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit

app = Flask(__name__)
app.config['SECRET_KEY'] = 'rahasia_postur_123'
socketio = SocketIO(app, cors_allowed_origins="*")

# -------------------------------------------------------------
# LOAD MODEL RANDOM FOREST ANDA DISINI
# -------------------------------------------------------------
try:
    model = joblib.load('model_random_forest.pkl')
    print("Model Random Forest berhasil dimuat!")
except Exception as e:
    model = None
    print(f"Gagal memuat model, sistem menggunakan mode simulasi. Error: {e}")

# ==============================================================================
# MAPPING LABEL UTK 12 KONDISI (11 POSTUR + 1 KOSONG) SAKLAR GAMBAR ANDA
# ==============================================================================
POSTURE_MAPPING = {
    "Ergonomically": {
        "image": "Ergonomically.png", 
        "msg": "Postur Duduk Ergonomis, Pertahankan!", 
        "color": "#2ecc71"  # Hijau
    },
    "Lateral Sitting Left": {
        "image": "Lateral Sitting Left.png", 
        "msg": "Peringatan: Posisi Condong ke Kiri!", 
        "color": "#e67e22"  # Oranye
    },
    "Lateral Sitting Right": {
        "image": "Lateral Sitting Right.png", 
        "msg": "Peringatan: Posisi Condong ke Kanan!", 
        "color": "#e67e22"  # Oranye
    },
    "Over Lap Left Back": {
        "image": "Over Lap Left Back.png", 
        "msg": "Peringatan: Duduk Miring ke Belakang Kiri!", 
        "color": "#f1c40f"  # Kuning
    },
    "Over Lap Left": {
        "image": "Over Lap Left.png", 
        "msg": "Peringatan: Posisi Kaki Tumpang Tindih Kiri!", 
        "color": "#f1c40f"  # Kuning
    },
    "Over Lap Right Back": {
        "image": "Over Lap Right Back.png", 
        "msg": "Peringatan: Duduk Miring ke Belakang Kanan!", 
        "color": "#f1c40f"  # Kuning
    },
    "Over Lap Right": {
        "image": "Over Lap Right.png", 
        "msg": "Peringatan: Posisi Kaki Tumpang Tindih Kanan!", 
        "color": "#f1c40f"  # Kuning
    },
    "Reclined Sitting": {
        "image": "Reclined Sitting.png", 
        "msg": "Posisi Bersandar Nyaman", 
        "color": "#3498db"  # Biru
    },
    "Sit All": {
        "image": "Sit All.png", 
        "msg": "Posisi Duduk Penuh pada Kursi", 
        "color": "#2ecc71"  # Hijau
    },
    "Sit Front": {
        "image": "Sit Front.png", 
        "msg": "Peringatan: Anda Duduk Terlalu Maju/di Ujung!", 
        "color": "#e67e22"  # Oranye
    },
    "Sitting Hunched Over": {
        "image": "Sitting Hunched Over.png", 
        "msg": "Bahaya! Posisi Duduk Membungkuk!", 
        "color": "#e74c3c"  # Merah
    },
    "tidak ada orang": {
        "image": "tidak ada orang.png", 
        "msg": "Kursi Kosong (Tidak Ada Orang)", 
        "color": "#7f8c8d"  # Abu-abu
    }
}

def prediksi_posisi_duduk(fsr_data):
    """
    Fungsi ini membaca 8 input sensor (4 FSR + 4 Flex), 
    mengecek status kursi, dan memprediksi jenis postur dengan ML.
    """
    # Jika semua sensor bernilai 0, otomatis "tidak ada orang"
    if sum(fsr_data) == 0:
        return "tidak ada orang"
    
    if model is None:
        return "Ergonomically" 
        
    input_data = np.array([fsr_data]) 
    hasil_prediksi = model.predict(input_data)
    return hasil_prediksi[0]

# ==============================================================================
# ROUTE DAN WEBSOCKET (MEMPERBAIKI ERROR 404 & MENGHUBUNGKAN DATA REALTIME)
# ==============================================================================

# 1. Menampilkan halaman utama dashboard web Anda
@app.route('/')
def index():
    return render_template('index.html')

# 2. Menerima kiriman data sensor (HTTP POST JSON) dari Node-RED
@app.route('/predict', methods=['POST'])
def predict_endpoint():
    try:
        content = request.json
        
        # Mengambil array 8 sensor dari JSON, misal format Node-RED: {"data": [0,0,0,1,1,1,0,1]}
        sensor_inputs = content.get('data', [])
        
        if len(sensor_inputs) != 8:
            return jsonify({"status": "error", "message": "Harus berisi 8 data sensor"}), 400
            
        # Jalankan prediksi ke model Random Forest
        label_hasil = prediksi_posisi_duduk(sensor_inputs)
        
        # Ambil konfigurasi visual gambar, teks pesan, dan warna berdasarkan hasil prediksi AI
        visual_data = POSTURE_MAPPING.get(label_hasil, POSTURE_MAPPING["tidak ada orang"])
        
        # Kemas data paket untuk dikirim via WebSocket ke index.html
        payload = {
            "label": label_hasil,
            "image": visual_data["image"],
            "message": visual_data["msg"],
            "color": visual_data["color"]
        }
        
        # Broadcast data secara real-time ke halaman web yang sedang terbuka
        socketio.emit('update_dashboard', payload)
        
        return jsonify({"status": "success", "prediction": label_hasil})
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# Event pendeteksi jika ada browser client yang terhubung ke server web
@socketio.on('connect')
def handle_connect():
    print("Browser Dashboard terhubung via WebSocket!")

# Jalankan server
if __name__ == '__main__':
    socketio.run(app, host='127.0.0.1', port=5000, debug=True)