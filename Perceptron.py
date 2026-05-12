import numpy as np
import matplotlib.pyplot as plt

class Perceptron:
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha  # Learning rate (kecepatan belajar)
        self.epoch = epoch  # Batas maksimal iterasi

    def weighted_sum(self, X):
        # Menghitung y_in = (X * weight) + bias
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        # Fungsi aktivasi bipolar: jika >= 0 maka 1, jika < 0 maka -1
        return np.where(self.weighted_sum(X) >= 0.0, 1, -1)

    def plot_decision_boundary(self, X, t, epoch):
        plt.figure()
        plt.scatter(X[:, 0], X[:, 1], c=t.ravel(), marker='o', edgecolors='k', cmap=plt.cm.RdYlBu)

        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        x_vals = np.linspace(x_min, x_max, 100)
        # Menghitung koordinat garis pemisah: w0 + w1*x1 + w2*x2 = 0
        if self.w_[2] != 0:
            y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]
            plt.plot(x_vals, y_vals, 'b-', label=f'Decision boundary (Epoch {epoch+1})')
        
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.title(f"Decision Boundary Pada Epoch {epoch+1}")
        plt.xlabel('X1')
        plt.ylabel('X2')
        plt.legend()
        plt.show()

    def fit(self, X, t):
        # Inisialisasi bobot dan bias dengan nol
        self.w_ = np.zeros(1 + X.shape[1])
        
        with open("HasilPerceptron.txt", "w") as f:
            f.write("Masalah OR dengan Perceptron\n")
            f.write("----------------------------\n")
            f.write(f"Input : \n{X}\n")
            f.write(f"Target: \n{t}\n\n")
            f.write(f"Bobot awal     : {self.w_[1:]}\n")
            f.write(f"Bias awal      : {self.w_[0]}\n")
            f.write(f"Learning rate  : {self.alpha}\n")
            f.write(f"Max Epoch      : {self.epoch}\n\n")

            for epoch in range(self.epoch):
                f.write(f"\nEpoch {epoch + 1}/{self.epoch}\n")
                f.write("----------\n")
                errors = []

                for xi, target in zip(X, t):
                    # Step 1: Hitung prediksi (Forward)
                    y_pred = self.predict(xi)
                    
                    # Step 2: Hitung error (Target - Prediksi)
                    error = target - y_pred
                    errors.append(error)

                    # Step 3: Update bobot & bias dengan Delta Rule jika ada error
                    if error != 0:
                        update = self.alpha * error
                        self.w_[1:] += update * xi
                        self.w_[0] += update
                    
                    f.write(f"Input: {xi}, Target: {target}, Predict: {y_pred}, Error: {error}, Bobot: {self.w_[1:]}, Bias: {self.w_[0]}\n")

                # Visualisasi garis pemisah setiap epoch
                self.plot_decision_boundary(X, t, epoch)

                # Hitung SSE untuk mengevaluasi akurasi model
                sse = sum(np.array(errors) ** 2)
                f.write(f"Sum Square Error (SSE): {sse}\n")

                # Berhenti jika SSE sudah 0 (semua target tercapai)
                if sse == 0:
                    f.write("--------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena SSE mencapai target.\n")
                    f.write(f"Bobot akhir : {self.w_[1:]}\n")
                    f.write(f"Bias akhir  : {self.w_[0]}\n")
                    break
                
                if epoch + 1 == self.epoch:
                    f.write("--------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena max epoch tercapai.\n")
                    f.write(f"Bobot akhir : {self.w_[1:]}\n")
                    f.write(f"Bias akhir  : {self.w_[0]}\n")
