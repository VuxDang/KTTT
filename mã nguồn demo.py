import numpy as np
import matplotlib.pyplot as plt

# --- CẤU HÌNH THAM SỐ ---
np.random.seed(42) # Cố định random để kết quả giống nhau mỗi lần chạy

NTx = 8          # Số ăng-ten phát
K = 4            # Số người dùng
M = 2            # Số mục tiêu radar
P_max = 10.0     # Công suất tối đa (W)
Noise_power = 1.0
Gamma_sensing = 10.0 # Ngưỡng SINR sensing (Linear)
Lambda_penalty = 10000.0 # Phạt nặng

# Tham số PSO
n_particles = 30
n_iterations = 50
dim = 2 * NTx * (K + M) # Số chiều không gian tìm kiếm

# --- TẠO DỮ LIỆU GIẢ LẬP (KÊNH TRUYỀN) ---
# Kênh người dùng (Rayleigh fading)
H_users = (np.random.randn(K, NTx) + 1j * np.random.randn(K, NTx)) / np.sqrt(2)

# Vector lái cho mục tiêu (Steering vectors)
def steering_vector(theta, n_ant):
    return np.exp(-1j * 2 * np.pi * 0.5 * np.arange(n_ant) * np.sin(np.deg2rad(theta)))

# Giả sử mục tiêu ở góc -30 và 30 độ
A_targets = np.array([steering_vector(-30, NTx), steering_vector(30, NTx)])

# --- CÁC HÀM XỬ LÝ CHÍNH ---
def decode(x):
    """Chuyển vector thực x thành ma trận phức W và S"""
    # x có kích thước [2 * NTx * (K+M)]
    # Nửa đầu là phần thực, nửa sau là phần ảo
    mid = len(x) // 2
    real = x[:mid]
    imag = x[mid:]
    complex_all = real + 1j * imag
    
    # Cắt mảng thành W và S
    split_idx = NTx * K
    W_flat = complex_all[:split_idx]
    S_flat = complex_all[split_idx:]
    
    W = W_flat.reshape(K, NTx)
    S = S_flat.reshape(M, NTx)
    return W, S

def calculate_cost(x):
    """Tính hàm mục tiêu (Cost = -SumRate + Phat)"""
    W, S = decode(x)
    
    # 1. Ràng buộc công suất (Chuẩn hóa nếu vượt)
    total_p = np.sum(np.abs(W)**2) + np.sum(np.abs(S)**2)
    if total_p > P_max:
        scale = np.sqrt(P_max / total_p)
        W *= scale
        S *= scale
        
    # 2. Tính Sum Rate
    rate_sum = 0
    for k in range(K):
        h_k = H_users[k]
        # Tín hiệu mong muốn
        sig = np.abs(np.dot(h_k, W[k]))**2
        # Nhiễu (Interference)
        interf = sum(np.abs(np.dot(h_k, W[j]))**2 for j in range(K) if j != k)
        interf += sum(np.abs(np.dot(h_k, S[m]))**2 for m in range(M))
        
        sinr = sig / (interf + Noise_power)
        rate_sum += np.log2(1 + sinr)
        
    # 3. Tính Phạt Sensing
    penalty = 0
    for m in range(M):
        a_m = A_targets[m]
        # Gain tại hướng mục tiêu
        sens_sig = np.abs(np.dot(np.conj(a_m), S[m]))**2
        sinr_sens = sens_sig / Noise_power
        
        if sinr_sens < Gamma_sensing:
            penalty += Lambda_penalty * (Gamma_sensing - sinr_sens)
            
    # PSO tìm Min, nên trả về -Rate
    return -rate_sum + penalty, rate_sum

# --- CHẠY PSO ---
print("Đang khởi chạy mô phỏng...")

# Khởi tạo
X = np.random.uniform(-1, 1, (n_particles, dim))
V = np.random.uniform(-0.1, 0.1, (n_particles, dim))
pbest = X.copy()
pbest_val = np.array([calculate_cost(x)[0] for x in X])

# Tìm gbest ban đầu
min_idx = np.argmin(pbest_val)
gbest = pbest[min_idx].copy()
gbest_val = pbest_val[min_idx]

history_rate = []

# Vòng lặp chính
for t in range(n_iterations):
    # Cập nhật w giảm dần
    w = 0.9 - 0.5 * (t / n_iterations)
    
    current_best_rate_iter = 0
    
    for i in range(n_particles):
        # Đánh giá vị trí mới
        val, rate = calculate_cost(X[i])
        
        # Cập nhật pbest
        if val < pbest_val[i]:
            pbest_val[i] = val
            pbest[i] = X[i].copy()
            
            # Cập nhật gbest
            if val < gbest_val:
                gbest_val = val
                gbest = pbest[i].copy()
                current_best_rate_iter = rate
    
    # Nếu iter này ko tìm thấy gbest mới, lấy rate của gbest cũ
    if current_best_rate_iter == 0:
        _, current_best_rate_iter = calculate_cost(gbest)
    
    history_rate.append(current_best_rate_iter)
    
    # Di chuyển hạt
    r1 = np.random.rand(dim)
    r2 = np.random.rand(dim)
    V[i] = w*V[i] + 1.5*r1*(pbest[i] - X[i]) + 1.5*r2*(gbest - X[i])
    X[i] = X[i] + V[i]
    
    if (t+1) % 10 == 0:
        print(f"Vòng {t+1}/{n_iterations} - Rate tốt nhất: {current_best_rate_iter:.4f}")

# --- VẼ HÌNH ---
plt.plot(history_rate, marker='o')
plt.title("Hội tụ của PSO (JCAS Max-Sum Rate)")
plt.xlabel("Số vòng lặp")
plt.ylabel("Sum Rate (bps/Hz)")
plt.grid()
plt.savefig('ket_qua_mo_phong.png')
print("Đã xong! Kiểm tra file 'ket_qua_mo_phong.png'")
plt.show()