# Pertemuan 7 – Backpropagation untuk Masalah XOR

Praktikum Kecerdasan Buatan | Semester 4

---

## Deskripsi

Program ini mengimplementasikan algoritma **Backpropagation** pada Jaringan Syaraf Tiruan (JST) untuk menyelesaikan masalah **XOR Bipolar**.

Masalah XOR tidak bisa diselesaikan oleh Perceptron (single layer) karena datanya tidak *linearly separable*. Dengan menambahkan **hidden layer** dan algoritma Backpropagation, jaringan mampu mempelajari pola non-linear tersebut.

---

## Parameter yang Digunakan

| Parameter      | Nilai   |
|----------------|---------|
| Learning Rate  | 0.3     |
| Max Epoch      | 1000    |
| Target Error   | 0.001   |
| Fungsi Aktivasi | Tanh (Sigmoid Bipolar) |

### Data Input XOR Bipolar

| x₁  | x₂  | Target (t) |
|-----|-----|------------|
| 1   | 1   | -1         |
| 1   | -1  | 1          |
| -1  | 1   | 1          |
| -1  | -1  | -1         |

---

## Struktur File

```
Pertemuan7-KB/
│
├── Backpropagation.py        # Kelas utama algoritma Backpropagation
├── Backpropagation_xor.py    # Script runner untuk masalah XOR
│
├── Perceptron.py             # Kelas utama algoritma Perceptron (Pertemuan sebelumnya)
├── Perceptron_or.py          # Script runner untuk masalah OR
│
├── hasilBackpropagation.txt  # Output hasil perhitungan (auto-generated)
├── HasilPerceptron.txt       # Output hasil Perceptron (auto-generated)
└── README.md
```

---

## Penjelasan Kode

### `Backpropagation.py`

**`__init__(alpha, epoch, target_error)`**
- Menyimpan hyperparameter: learning rate, max epoch, target error.
- Inisialisasi bobot (`w_hidden`, `w_output`) dan bias (`b_hidden`, `b_output`) secara **random** antara 0–1.
- Arsitektur: 2 input → 2 hidden neuron → 1 output.

**`bi_sigmoid(x)`**
- Fungsi aktivasi: **tanh(x)** (Sigmoid Bipolar).
- Output berada di rentang [-1, 1], cocok untuk data bipolar.

**`deriv_bi_sigmoid(x)`**
- Turunan dari tanh: **1 - x²**
- Digunakan saat backward propagation untuk menghitung delta.

**`fit(X, t)`** — *Fungsi Utama Training*

Proses per epoch:
1. **Forward Propagation**
   - Hitung `h_in = X · w_hidden + b_hidden`
   - Aktivasi: `h = tanh(h_in)`
   - Hitung `y_in = h · w_output + b_output`
   - Aktivasi: `y = tanh(y_in)` → output prediksi

2. **Backward Propagation**
   - Hitung error: `error = target - y`
   - Delta output: `d_y = error × (1 - y²)`
   - Error hidden: `error_h = d_y · w_output.T`
   - Delta hidden: `d_h = error_h × (1 - h²)`

3. **Update Bobot & Bias**
   - `w_output += h.T · d_y × alpha`
   - `b_output += sum(d_y) × alpha`
   - `w_hidden += xi · d_h × alpha`
   - `b_hidden += sum(d_h) × alpha`

4. **Kondisi Berhenti**
   - Jika SSE < `target_error` → training selesai lebih awal.
   - Jika `epoch` mencapai max epoch → training berhenti.

**`plot_error(errors, epoch)`**
- Menampilkan grafik penurunan **Sum Square Error (SSE)** per epoch menggunakan Matplotlib.

---

## Cara Menjalankan

### Prasyarat
Pastikan Python dan library berikut sudah terinstal:
```bash
pip install numpy matplotlib
```

### Jalankan XOR dengan Backpropagation
```bash
python Backpropagation_xor.py
```

### Jalankan OR dengan Perceptron (opsional)
```bash
python Perceptron_or.py
```

---

## Output yang Dihasilkan

1. **`hasilBackpropagation.txt`**  
   File teks berisi log detail setiap epoch: bobot awal, proses forward & backward propagation, delta, bobot baru, dan SSE.

2. **Grafik SSE**  
   Grafik penurunan error (SSE) dari epoch ke epoch ditampilkan otomatis setelah training selesai.

---

## Catatan

- Bobot diinisialisasi secara **random**, sehingga hasil setiap kali dijalankan bisa sedikit berbeda.
- Jika SSE belum mencapai target setelah 1000 epoch, program tetap berhenti dan menampilkan bobot akhir.
