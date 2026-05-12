import numpy as np
import matplotlib.pyplot as plt

class Backpropagation:
    def __init__(self, alpha, epoch, target_error):
        self.alpha = alpha              # Learning rate
        self.epoch = epoch              # Maksimum iterasi
        self.target_error = target_error  # Batas SSE untuk berhenti

        self.n_input = 2
        self.n_hidden = 2
        self.n_output = 1

        # Bobot dan bias diinisialisasi random agar tiap run berbeda
        self.w_hidden = np.random.rand(self.n_input, self.n_hidden)
        self.b_hidden = np.random.rand(1, self.n_hidden)

        self.w_output = np.random.rand(self.n_hidden, self.n_output)
        self.b_output = np.random.rand(1, self.n_output)

    def bi_sigmoid(self, x):
        # Fungsi aktivasi tanh → output rentang [-1, 1], cocok untuk data bipolar
        return np.tanh(x)

    def deriv_bi_sigmoid(self, x):
        # Turunan tanh: 1 - tanh(x)² → dipakai saat backward propagation
        return 1 - x**2

    def plot_error(self, x, epoch):
        plt.figure()
        plt.plot(range(1, epoch + 1), x, linestyle='--', color='b', label='Error')

        final_error = x[-1]
        plt.annotate(f'Epoch {epoch}, Error: {final_error:.4f}',
                     xy=(epoch, final_error),
                     xytext=(epoch - len(x) * 0.2, final_error + 0.05),
                     arrowprops=dict(facecolor='black', arrowstyle="->"),
                     fontsize=10, color='red')

        plt.title('Perbaikan Error Setiap Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Sum Square Error (SSE)')
        plt.grid(True)
        plt.legend()
        plt.show()

    def fit(self, X, t):
        errors_per_epoch = []

        with open("hasilBackpropagation.txt", "w") as f:
            # Tulis header: input, target, bobot awal, dan parameter
            f.write("Masalah XOR dengan Backpropagation\n")
            f.write("----------------------------------\n")
            f.write(f"Input : \n{X}\n")
            f.write(f"Target: \n{t}\n\n")
            f.write(f"Bobot awal hidden layer :\n{self.w_hidden}\n")
            f.write(f"Bias awal hidden layer  :\n{self.b_hidden}\n")
            f.write(f"Bobot awal output layer :\n{self.w_output}\n")
            f.write(f"Bias awal output layer  :\n{self.b_output}\n\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch     : {self.epoch}\n\n")

            for epoch in range(self.epoch):
                f.write("--------------------------------------------------\n")
                f.write(f"Epoch {epoch + 1}/{self.epoch}\n")
                f.write("----------\n")

                total_error = 0
                count = 1
                output_list = []

                for xi, target in zip(X, t):
                    f.write(f"Data ke-{count}\n----------\n")
                    f.write("Forward Propagation\n")

                    # ── FORWARD PROPAGATION ──────────────────────────────
                    # Step 1: Hitung net input ke hidden layer
                    h_in = np.dot(xi, self.w_hidden) + self.b_hidden
                    f.write(f"Operasi input ke hidden layer:\n{h_in}\n")

                    # Step 2: Aktivasi hidden layer dengan tanh
                    h = self.bi_sigmoid(h_in)
                    f.write(f"Aktivasi hasil operasi hidden layer:\n{h}\n")

                    # Step 3: Hitung net input ke output layer
                    y_in = np.dot(h, self.w_output) + self.b_output
                    f.write(f"Operasi hidden ke output layer:\n{y_in}\n")

                    # Step 4: Aktivasi output layer dengan tanh → prediksi akhir
                    y = self.bi_sigmoid(y_in)
                    output_list.append(y)
                    f.write(f"Aktivasi hasil operasi output layer:\n{y}\n")

                    f.write("Backward Propagation\n")

                    # ── BACKWARD PROPAGATION ─────────────────────────────
                    # Step 5: Hitung error = selisih target dan output
                    error = target - y
                    total_error += np.sum(error**2)  # Akumulasi SSE
                    f.write(f"Error:\n{error}\n")

                    # Step 6: Delta output = error × turunan aktivasi output
                    d_y = error * self.deriv_bi_sigmoid(y)
                    f.write(f"Delta output (d_y):\n{d_y}\n")

                    # Step 7: Propagasikan error ke hidden layer
                    error_h = np.dot(d_y, self.w_output.T)
                    f.write(f"Error hidden layer (error_h):\n{error_h}\n")

                    # Step 8: Delta hidden = error_hidden × turunan aktivasi hidden
                    d_h = error_h * self.deriv_bi_sigmoid(h)
                    f.write(f"Delta hidden layer (d_h):\n{d_h}\n")

                    # ── UPDATE BOBOT & BIAS ──────────────────────────────
                    # Update output layer: w += h.T × d_y × alpha
                    self.w_output += np.dot(h.T, d_y) * self.alpha
                    self.b_output += np.sum(d_y, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bobot output layer baru:\n{self.w_output}\n")
                    f.write(f"Bias output layer baru :\n{self.b_output}\n")

                    # Update hidden layer: w += xi × d_h × alpha
                    self.w_hidden += np.dot(xi.reshape(self.n_input, 1), d_h) * self.alpha
                    self.b_hidden += np.sum(d_h, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bobot hidden layer baru:\n{self.w_hidden}\n")
                    f.write(f"Bias hidden layer baru :\n{self.b_hidden}\n")

                    f.write("--------------------------------------------------\n")
                    count += 1

                # ── CEK KONDISI BERHENTI ─────────────────────────────────
                # SSE rata-rata per data dalam satu epoch
                average_error = total_error / len(X)
                errors_per_epoch.append(average_error)

                output_res = np.array(output_list).flatten().reshape(1, 4)
                f.write(f"Output : {output_res}\n")
                f.write(f"Sum Square Error (SSE) epoch ke-{epoch + 1}: {average_error}\n")

                # Berhenti jika SSE sudah di bawah target atau sudah epoch terakhir
                if average_error < self.target_error or epoch + 1 == self.epoch:
                    f.write("--------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    if average_error < self.target_error:
                        f.write("Sum Square Error (SSE) mencapai target.\n")
                    else:
                        f.write("max epoch tercapai.\n")

                    f.write(f"Bobot akhir hidden layer :\n{self.w_hidden}\n")
                    f.write(f"Bias akhir hidden layer  :\n{self.b_hidden}\n")
                    f.write(f"Bobot akhir output layer :\n{self.w_output}\n")
                    f.write(f"Bias akhir output layer  :\n{self.b_output}\n")

                    self.plot_error(errors_per_epoch, epoch + 1)
                    break
