import matplotlib.pyplot as plt
from time_test import run_program_and_extract_times_m, run_program_and_extract_times_r, run_program_and_extract_times_c, run_program_and_extract_times_f
import csv
import numpy as np

N_list = [32, 64, 128, 256, 512, 1024]

# test matrix mutiplication
blas_times = []
naive_times = []
for N in N_list:
    blas_time, naive_time = run_program_and_extract_times_m(N)
    blas_times.append(blas_time)
    naive_times.append(naive_time)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.loglog(N_list, blas_times, marker='o', label='BLAS')
ax1.loglog(N_list, naive_times, marker='o', label='Naive')
ax1.set_xlabel('Matrix Size (N)')
ax1.set_ylabel('Average Time (seconds)')
ax1.set_title('Matrix Multiplication Performance')
ax1.legend()
ax1.grid(True, which="both", ls="--")

ratios_m = [naive / blas if blas != 0 else 0 for naive, blas in zip(naive_times, blas_times)]
ax2.loglog(N_list, ratios_m, marker='o', linestyle='-')
ax2.set_xlabel('Matrix Size (N)')
ax2.set_ylabel('Time Ratio (Naive / BLAS)')
ax2.set_title('Matrix Multiplication Time Ratio')
ax2.grid(True)

plt.tight_layout()
plt.savefig('plot/matrix_multiplication_performance.png')
plt.close()

# test real diagonalization
qr_times_r = []
dc_times_r = []
for N in N_list:
    qr_time, dc_time = run_program_and_extract_times_r(N)
    qr_times_r.append(qr_time)
    dc_times_r.append(dc_time)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.loglog(N_list, qr_times_r, marker='o', label='QR Algorithm')
ax1.loglog(N_list, dc_times_r, marker='o', label='Divide & Conquer')
ax1.set_xlabel('Matrix Size (N)')
ax1.set_ylabel('Average Time (seconds)')
ax1.set_title('Real Diagonalization Performance')
ax1.legend()
ax1.grid(True, which="both", ls="--")

ratios_r = [qr / dc if dc != 0 else 0 for qr, dc in zip(qr_times_r, dc_times_r)]
ax2.loglog(N_list, ratios_r, marker='o', linestyle='-')
ax2.set_xlabel('Matrix Size (N)')
ax2.set_ylabel('Time Ratio (QR / Divide & Conquer)')
ax2.set_title('Real Diagonalization Time Ratio')
ax2.grid(True)

plt.tight_layout()
plt.savefig('plot/real_diagonalization_performance.png')
plt.close()

# test complex diagonalization
qr_times_c = []
dc_times_c = []
for N in N_list:
    qr_time, dc_time = run_program_and_extract_times_c(N)
    qr_times_c.append(qr_time)
    dc_times_c.append(dc_time)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.loglog(N_list, qr_times_c, marker='o', label='QR Algorithm')
ax1.loglog(N_list, dc_times_c, marker='o', label='Divide & Conquer')
ax1.set_xlabel('Matrix Size (N)')
ax1.set_ylabel('Average Time (seconds)')
ax1.set_title('Complex Diagonalization Performance')
ax1.legend()
ax1.grid(True, which="both", ls="--")

ratios_c = [qr / dc if dc != 0 else 0 for qr, dc in zip(qr_times_c, dc_times_c)]
ax2.loglog(N_list, ratios_c, marker='o', linestyle='-')
ax2.set_xlabel('Matrix Size (N)')
ax2.set_ylabel('Time Ratio (QR / Divide & Conquer)')
ax2.set_title('Complex Diagonalization Time Ratio')
ax2.grid(True)

plt.tight_layout()
plt.savefig('plot/complex_diagonalization_performance.png')
plt.close()

# test FFT-based Gaussian elimination
fft_times_1 = []
fft_times_2 = []
N_list1 = []
N_list2 = []
for i in range(4, 17):
    N = 2 ** i
    N_list1.append(N)
    fft_times_1.append(run_program_and_extract_times_f(N))
    N_list2.append(N-1)
    fft_times_2.append(run_program_and_extract_times_f(N-1))
plt.figure(figsize=(10, 6))
plt.loglog(N_list1, fft_times_1, marker='o', label='FFT-based Gaussian Elimination (N=2^i)')
plt.loglog(N_list2, fft_times_2, marker='o', label='FFT-based Gaussian Elimination (N=2^i-1)')
plt.xlabel('Matrix Size (N)')
plt.ylabel('Average Time (seconds)')
plt.title('FFT-based Gaussian Elimination Performance')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.tight_layout()
plt.savefig('plot/fft_gaussian_elimination_performance.png')
plt.close()

# visualize FFT result from data/fft_result.csv
x_values = []
amplitude_values = []
k_values = []
magnitude_values = []
with open('../data/fft_result.csv', 'r') as file:
    reader = csv.reader(file)
    next(reader)  # skip header
    for row in reader:
        x_values.append(float(row[0]))
        amplitude_values.append(float(row[1]))
        k_values.append(float(row[2]))
        magnitude_values.append(float(row[3]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Time domain: x vs amplitude
ax1.plot(x_values, amplitude_values, marker='o', markersize=2, linestyle='-')
ax1.set_xlabel('x')
ax1.set_ylabel('Amplitude')
ax1.set_title('Time Domain (Gaussian Function)')
ax1.grid(True)

# Frequency domain: k vs magnitude
N = len(k_values)
k_shifted = np.arange(N) - N//2
magnitude_shifted = np.fft.fftshift(magnitude_values)
ax2.plot(k_shifted, magnitude_shifted, marker='o', markersize=2, linestyle='-')
ax2.set_xlabel('k (Wave number)')
ax2.set_ylabel('Magnitude')
ax2.set_title('Frequency Domain (FFT of Gaussian)')
ax2.grid(True)

plt.tight_layout()
plt.savefig('plot/fft_result_visualization.png')
plt.close()
