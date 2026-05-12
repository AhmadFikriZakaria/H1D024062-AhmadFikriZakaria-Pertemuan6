# Import library
import numpy as np
import Backpropagation as b

# Inisialisasi input dan target (XOR Bipolar)
x = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[-1], [1], [1], [-1]])

# Pemanggilan model Backpropagation
# Sesuai modul: alpha=0.3, epoch=1000, target_error=0.001
model = b.Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(x, t)

print("Pelatihan Selesai. Silakan cek file hasilBackpropagation.txt untuk detail perhitungan.")
