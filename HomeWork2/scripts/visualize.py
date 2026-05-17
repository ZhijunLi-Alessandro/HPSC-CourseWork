import matplotlib.pyplot as plt
from run_program import run_matmul_and_extract_time, run_pi_test
import csv
import numpy as np

N_list = [16, 32, 64, 128, 256, 512, 1024, 2048]

# test matrix mutiplication
blas_times = []
ijk_times = []
ikj_times = []
for N in N_list:
    blas_time, ijk_time, ikj_time = run_matmul_and_extract_time(N)
    blas_times.append(blas_time)
    ijk_times.append(ijk_time)
    ikj_times.append(ikj_time)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

ax1.loglog(N_list, blas_times, marker='o', label='BLAS')
ax1.loglog(N_list, ijk_times, marker='o', label='i-j-k loop')
ax1.loglog(N_list, ikj_times, marker='o', label='i-k-j loop')
ax1.set_xlabel('Matrix Size (N)')
ax1.set_ylabel('Average Time (seconds)')
ax1.set_title('Matrix Multiplication Performance')
ax1.legend()
ax1.grid(True, which="both", ls="--")

ratios_ijk = [ijk / blas if blas != 0 else 0 for ijk, blas in zip(ijk_times, blas_times)]
ratios_ikj = [ikj / blas if blas != 0 else 0 for ikj, blas in zip(ikj_times, blas_times)]
ax2.loglog(N_list, ratios_ijk, marker='o', linestyle='-', label='i-j-k loop / BLAS')
ax2.loglog(N_list, ratios_ikj, marker='o', linestyle='-', label='i-k-j loop / BLAS')
ax2.set_xlabel('Matrix Size (N)')
ax2.set_ylabel('Time Ratio')
ax2.set_title('Matrix Multiplication Time Ratio')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('plot/matrix_multiplication_performance.png')
plt.close()


samples_list = [10**i for i in range(3, 9)]
errors = []
for n in samples_list:
    pi_val, _ = run_pi_test(n, n_procs=1)
    errors.append(abs(pi_val - np.pi))

# 2. (Time vs Procs)
n_fixed = 10**8 # 100M Fixed
procs_list = [1, 2, 4, 8, 12, 16]
times = []
for p in procs_list:
    _, t = run_pi_test(n_fixed, n_procs=p)
    times.append(t)

# --- FIGURE ---
# Plot 1: Error Convergence
plt.figure(figsize=(6, 5))
plt.loglog(samples_list, errors, 'o-', label='Absolute Error')
plt.axhline(0, color='black', lw=1)
theoretical = [1.0/np.sqrt(n) for n in samples_list]
plt.loglog(samples_list, theoretical, '--', label=r'Theoretical $1/\sqrt{N}$')
plt.title('Pi Accuracy Convergence')
plt.xlabel('Number of Samples (N)')
plt.ylabel(r'Error $| \pi_{est} - \pi_{true} |$')
plt.legend()
plt.grid(True, which="both", ls="--")

plt.tight_layout()
plt.savefig('plot/pi_accuracy_analysis.png')
print("Plots saved to plot/pi_accuracy_analysis.png")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

# Plot 2: The running time v.s. the number of processes
ax1.plot(procs_list, times, 's-', color='orange')
ax1.set_title(f'Execution Time (N={n_fixed:.0e})')
ax1.set_xlabel('Number of Processes')
ax1.set_ylabel('Time (seconds)')
ax1.grid(True)

# Plot 3: Acceleration ratio and efficiency
speedup = [times[0] / t for t in times]
ax2.plot(procs_list, speedup, 'D-', label='Measured Speedup')
ax2.plot(procs_list, procs_list, '--', color='gray', label='Ideal Speedup')
ax2.set_title('Parallel Speedup')
ax2.set_xlabel('Number of Processes')
ax2.set_ylabel('Speedup $S = T_1 / T_p$')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('plot/pi_performance_analysis.png')
print("Plots saved to plot/pi_performance_analysis.png")
