<div align="center">

# Salary Prediction: Simple Linear Regression
### Implementasi Manual dengan Algoritma Gradient Descent

---
</div>

## Deskripsi Proyek
Proyek ini bertujuan untuk memprediksi gaji berdasarkan lama pengalaman kerja menggunakan model **Linear Regression**. Berbeda dengan penggunaan pustaka otomatis, proyek ini mengimplementasikan fungsi prediksi, fungsi biaya (*cost function*), dan optimasi *gradient descent* secara manual menggunakan **NumPy**.



---

## 
Dataset yang digunakan adalah `Salary_Data.csv` yang terdiri dari dua kolom utama:
* **YearsExperience**: Jumlah tahun pengalaman kerja (Feature $x$).
* **Salary**: Gaji tahunan (Target $y$).

---

## Landasan Teori

### 1. Fungsi Hipotesis
Model memprediksi output menggunakan persamaan garis lurus:
$$h(x) = w_0 + w_1 x$$

### 2. Fungsi Biaya (Cost Function)
Untuk mengukur tingkat kesalahan model, digunakan *Mean Squared Error* (MSE):
$$J(w_0, w_1) = \frac{1}{2m} \sum_{i=1}^{m} (h_w(x^{(i)}) - y^{(i)})^2$$



### 3. Gradient Descent
Pembaruan parameter dilakukan secara iteratif untuk meminimalkan nilai $J$:
* **Update Intercept ($w_0$):**
    $$w_0 := w_0 - \alpha \frac{1}{m} \sum_{i=1}^{m} (h(x^{(i)}) - y^{(i)})$$
* **Update Slope ($w_1$):**
    $$w_1 := w_1 - \alpha \frac{1}{m} \sum_{i=1}^{m} (h(x^{(i)}) - y^{(i)}) \cdot x^{(i)}$$

---

## Implementasi Kode

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Data
df = pd.read_csv("Salary_Data.csv")
x = df[['YearsExperience']].to_numpy()
y = df[['Salary']].to_numpy()

# 2. Definisi Fungsi
def predict(w, x):
    return w[0] + w[1] * x

def cost_function(y, pred):
    return ((pred - y)**2).sum(axis=0) / (2 * y.shape[0])

# 3. Hyperparameter
w = np.array([0.0, 0.0]) 
alpha = 0.01 
epoch = 5000 
m = y.shape[0]

# 4. Training Loop
cost_history = []
for i in range(epoch):
    output = predict(w, x)
    error = output - y
    
    # Hitung Gradien
    gradient0 = np.sum(error) / m
    gradient1 = np.sum(error * x) / m
    
    # Update Weights
    w[0] -= alpha * gradient0
    w[1] -= alpha * gradient1
    
    # Simpan History
    current_cost = cost_function(y, output)
    cost_history.append(current_cost.item())

print(f"Final Weights: {w}")