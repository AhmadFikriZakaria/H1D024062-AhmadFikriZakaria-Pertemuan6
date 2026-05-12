import numpy as np
import Perceptron as p

# Data XOR bipolar: nilai hanya 1 atau -1 (bukan 0/1)
x = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([1, 1, 1, -1])  # Target OR bipolar

# Inisialisasi model dengan learning rate 0.1 dan max 10 epoch
model = p.Perceptron(alpha=0.1, epoch=10)
model.fit(x, t)

print("Pelatihan Selesai. Silakan cek file HasilPerceptron.txt untuk detail perhitungan.")
