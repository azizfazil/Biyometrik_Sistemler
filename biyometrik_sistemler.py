## 🐍 biometric_analysis.py 

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Veri yükleme ve normalizasyon
# -----------------------------
features_file = np.load("Features.npy")
features = features_file['Features']
features = features[:, :100, :]  # İlk 100 kişi
features = (features - np.min(features)) / (np.max(features) - np.min(features))  # 0-1 arası normalize

# -----------------------------
# Öklid mesafesi üzerinden skor hesaplama
# -----------------------------
def calculate_score(vec1, vec2):
    """Öklid mesafesi -> skor"""
    dist = np.linalg.norm(vec1 - vec2)
    return 1 / (1 + dist)

# -----------------------------
# Genuine ve Imposter skorları
# -----------------------------
genuine_scores = []
imposter_scores = []

num_sessions, num_people, _ = features.shape

# Genuine skorları (aynı kişi farklı zaman)
for person in range(num_people):
    for i in range(num_sessions):
        for j in range(i + 1, num_sessions):
            genuine_scores.append(calculate_score(features[i, person], features[j, person]))

# Imposter skorları (farklı kişiler, aynı oturum)
for session in range(num_sessions):
    for i in range(num_people):
        for j in range(i + 1, num_people):
            imposter_scores.append(calculate_score(features[session, i], features[session, j]))

genuine_scores = np.array(genuine_scores)
imposter_scores = np.array(imposter_scores)

# -----------------------------
# Grafik 1: Skor dağılımları
# -----------------------------
plt.figure(figsize=(10,6))
plt.hist(genuine_scores, bins=50, alpha=0.6, label="Genuine Scores", color='blue')
plt.hist(imposter_scores, bins=50, alpha=0.6, label="Imposter Scores", color='orange')
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.title("Genuine vs Imposter Score Distribution")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# -----------------------------
# FAR ve FRR hesaplama
# -----------------------------
thresholds = np.linspace(0, 1, 200)
far_list = []
frr_list = []

for t in thresholds:
    far = np.sum(imposter_scores >= t) / len(imposter_scores)
    frr = np.sum(genuine_scores < t) / len(genuine_scores)
    far_list.append(far)
    frr_list.append(frr)

far_list = np.array(far_list)
frr_list = np.array(frr_list)

# -----------------------------
# EER hesaplama
# -----------------------------
eer_index = np.argmin(np.abs(far_list - frr_list))
eer_threshold = thresholds[eer_index]
eer_value = far_list[eer_index]

# -----------------------------
# Grafik 2: FAR & FRR vs Threshold
# -----------------------------
plt.figure(figsize=(10,6))
plt.plot(thresholds, far_list, label="FAR", color='red', linewidth=2)
plt.plot(thresholds, frr_list, label="FRR", color='green', linewidth=2)
plt.scatter(eer_threshold, eer_value, color='blue', s=100, label=f"EER = {eer_value:.3f}")
plt.axvline(eer_threshold, color='blue', linestyle='--', linewidth=1)
plt.xlabel("Threshold")
plt.ylabel("Error Rate")
plt.title("FAR & FRR vs Threshold")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# -----------------------------
# Grafik 3: FAR vs FRR
# -----------------------------
plt.figure(figsize=(8,6))
plt.plot(far_list, frr_list, color='purple', linewidth=2)
plt.scatter(eer_value, eer_value, color='blue', s=100, label=f"EER Point = {eer_value:.3f}")
plt.xlabel("FAR")
plt.ylabel("FRR")
plt.title("FRR vs FAR Curve")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# -----------------------------
# Konsola EER yazdır
# -----------------------------
print(f"EER: {eer_value:.4f}")
print(f"EER Threshold: {eer_threshold:.4f}")