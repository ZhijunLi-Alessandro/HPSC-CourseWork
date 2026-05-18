#!/usr/bin/env python3
import os
import subprocess
import re
import csv
import numpy as np
import matplotlib.pyplot as plt

EXECUTABLE = "bin/laplace_solver"
OUTPUT_DIR = "data/logical"
MAX_CORES = 16

# 强扩展性基准：固定全局网格
STRONG_NX, STRONG_NY = 2048, 2048 

# 弱扩展性基准：固定单核负责的网格大小 (单位：每核512x512)
WEAK_BASE_NX, WEAK_BASE_NY = 512, 512
# ==================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_cmd(mpi_num, omp_num, nx, ny, px=None, py=None):
    """运行单次测试命令并解析墙上时间 (Wall time)"""
    # 设置 OpenMP 线程环境变量
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_num)
    
    # 构建 mpirun 命令
    cmd = ["mpirun", '--use-hwthread-cpus', "-np", str(mpi_num), "--bind-to", "none"]
    
    # 针对 WSL 环境，建议加上进程绑定参数（可选，若不支持可删去）
    # cmd += ["--bind-to", "core"] 
    
    cmd += [EXECUTABLE]
    
    # 显式指定处理器拓扑（如果传入了px, py）
    if px and py:
        cmd += ["--px", str(px), "--py", str(py)]
        
    # 传入必选的全局网格长宽
    cmd += [str(nx), str(ny)]
    
    print(f"Running: OMP_NUM_THREADS={omp_num} {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        stdout = result.stdout
        
        # 使用正则解析 C 程序输出的 Wall time
        time_match = re.search(r"Wall time:\s*([\d\.]+)\s*s", stdout)
        iter_match = re.search(r"Solver converged in\s*(\d+)\s*iterations", stdout)
        
        if time_match:
            return float(time_match.group(1)), int(iter_match.group(1)) if iter_match else 0
        else:
            print(f"Error parsing output:\n{stdout}")
            return None, None
    except Exception as e:
        print(f"Execution failed: {e}")
        return None, None

def test_strong_scaling():
    """测试强扩展性 (Strong Scaling)"""
    print("\n=== Starting Strong Scaling Tests ===")
    results = []
    
    # 1. 纯 OpenMP 扩展性 (1 MPI 进程, 线程数 1~MAX_CORES)
    for t in [1, 2, 4, 8, 16]:
        t_wall, iters = run_cmd(mpi_num=1, omp_num=t, nx=STRONG_NX, ny=STRONG_NY)
        if t_wall:
            results.append({"mode": "Pure_OMP", "cores": t, "mpi": 1, 
                            "omp": t, "time": t_wall, "iters": iters, "loads": 1})

    # 2. 纯 MPI 扩展性 (1 OMP 线程, 进程数 1~MAX_CORES)
    # 显式指定 px, py 确保 2D 分割
    mpi_configs = [
        {"p": 1,  "px": 1, "py": 1},
        {"p": 2,  "px": 2, "py": 1},
        {"p": 4,  "px": 2, "py": 2},
        {"p": 8,  "px": 4, "py": 2},
        {"p": 16, "px": 4, "py": 4},
    ]
    for cfg in mpi_configs:
        t_wall, iters = run_cmd(mpi_num=cfg["p"], omp_num=1, nx=STRONG_NX, ny=STRONG_NY, px=cfg["px"], py=cfg["py"])
        if t_wall:
            results.append({"mode": "Pure_MPI", "cores": cfg["p"], "mpi": cfg["p"], 
                            "omp": 1, "time": t_wall, "iters": iters, "loads": 1})

    # 保存数据到 CSV
    csv_path = os.path.join(OUTPUT_DIR, "strong_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "cores", "mpi", "omp", "time", "iters", "loads"])
        writer.writeheader()
        writer.writerows(results)
    return results

def test_weak_scaling():
    """测试弱扩展性 (Weak Scaling)"""
    print("\n=== Starting Weak Scaling Tests ===")
    results = []
    
    # 1. 纯 OpenMP 弱扩展性：网格仅在 X 方向随线程数成比例变大
    for t in [1, 2, 4, 8, 16]:
        nx = WEAK_BASE_NX * t
        ny = WEAK_BASE_NY
        t_wall, iters = run_cmd(mpi_num=1, omp_num=t, nx=nx, ny=ny)
        if t_wall:
            results.append({"mode": "Pure_OMP", "cores": t, "mpi": 1, 
                            "omp": t, "time": t_wall, "iters": iters, "loads": t})
            
    # 2. 纯 MPI 弱扩展性：网格随着 2D 拓扑形状等比例变大
    mpi_configs = [
        {"p": 1,  "px": 1, "py": 1, "scale_x": 1, "scale_y": 1},
        {"p": 2,  "px": 2, "py": 1, "scale_x": 2, "scale_y": 1},
        {"p": 4,  "px": 2, "py": 2, "scale_x": 2, "scale_y": 2},
        {"p": 8,  "px": 4, "py": 2, "scale_x": 4, "scale_y": 2},
        {"p": 16, "px": 4, "py": 4, "scale_x": 4, "scale_y": 4},
    ]
    for cfg in mpi_configs:
        nx = WEAK_BASE_NX * cfg["scale_x"]
        ny = WEAK_BASE_NY * cfg["scale_y"]
        t_wall, iters = run_cmd(mpi_num=cfg["p"], omp_num=1, nx=nx, ny=ny, px=cfg["px"], py=cfg["py"])
        if t_wall:
            results.append({"mode": "Pure_MPI", "cores": cfg["p"], "mpi": cfg["p"], 
                            "omp": 1, "time": t_wall, "iters": iters, "loads": cfg["p"]})

    # 保存数据
    csv_path = os.path.join(OUTPUT_DIR, "weak_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "cores", "mpi", "omp", "time", "iters", "loads"])
        writer.writeheader()
        writer.writerows(results)
    return results

def test_hybrid_mix_at_16_cores():
    """专项测试：固定总核数为 16, 变换 MPI 进程与 OpenMP 线程的最佳配比检验"""
    print("\n=== Starting Fixed 16-Core Hybrid Mix Efficiency Comparison ===")
    results = []
    mix_configs = [
        {"label": "1 MPI x 16 OMP\n(Pure OMP)", "mpi": 1, "omp": 16, "px": 1, "py": 1},
        {"label": "2 MPI x 8 OMP\n(Hybrid)",   "mpi": 2, "omp": 8, "px": 2, "py": 1},
        {"label": "4 MPI x 4 OMP\n(Hybrid)",   "mpi": 4, "omp": 4, "px": 2, "py": 2},
        {"label": "8 MPI x 2 OMP\n(Hybrid)",   "mpi": 8, "omp": 2, "px": 4, "py": 2},
        {"label": "16 MPI x 1 OMP\n(Pure MPI)",   "mpi": 16, "omp": 1, "px": 4, "py": 4},
    ]
    for cfg in mix_configs:
        t_wall, iters = run_cmd(mpi_num=cfg["mpi"], omp_num=cfg["omp"], nx=STRONG_NX, ny=STRONG_NY, px=cfg["px"], py=cfg["py"])
        if t_wall:
            results.append({
                "config": cfg["label"],
                "total_time": t_wall,
                "per_step_time": t_wall / iters if iters else 0
            })
            
    with open(os.path.join(OUTPUT_DIR, "hybrid_16cores_mix.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "total_time", "per_step_time"])
        writer.writeheader()
        writer.writerows(results)

def plot_results():
    """读取 CSV 并绘制合并的 Scaling 图 (总时间 vs 单步时间)"""
    import os, csv
    import matplotlib.pyplot as plt

    # ---------- 辅助函数：从 CSV 读取数据并预计算 ----------
    def load_data(path):
        data = {"Pure_OMP": {"cores":[], "time":[], "iters":[], "loads":[]},
                "Pure_MPI": {"cores":[], "time":[], "iters":[], "loads":[]}}
        if not os.path.exists(path):
            return None
        with open(path, "r") as f:
            for row in csv.DictReader(f):
                mode = row["mode"]
                data[mode]["cores"].append(int(row["cores"]))
                data[mode]["time"].append(float(row["time"]))
                data[mode]["iters"].append(int(row["iters"]))
                data[mode]["loads"].append(int(row["loads"]))
        for mode in data:
            d = data[mode]
            if not d["cores"]:
                continue
            # 总时间加速比/效率
            t1 = d["time"][0]
            d["speedup_total"] = [t1 / t for t in d["time"]]
            d["eff_total"] = [s * l / c for s, l, c in zip(d["speedup_total"], d["loads"], d["cores"])]
            # 单步时间
            d["t_step"] = [t / i for t, i in zip(d["time"], d["iters"])]
            t1_step = d["t_step"][0]
            d["speedup_step"] = [t1_step / t for t in d["t_step"]]
            d["eff_step"] = [s * l / c for s, l, c in zip(d["speedup_step"], d["loads"], d["cores"])]
        return data

    # ---------- 绘制 Strong Scaling ----------
    strong_path = os.path.join(OUTPUT_DIR, "strong_scaling.csv")
    data_s = load_data(strong_path)
    if data_s:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        styles = {"Pure_OMP": ("o", "darkorange"), "Pure_MPI": ("s", "teal")}
        for mode, (m, c) in styles.items():
            d = data_s[mode]
            # 总时间：实线
            ax1.plot(d["cores"], d["speedup_total"], m+'-', color=c, label=f"{mode} (total)")
            ax2.plot(d["cores"], d["eff_total"],   m+'-', color=c, label=f"{mode} (total)")
            # 单步时间：虚线
            ax1.plot(d["cores"], d["speedup_step"], m+'--', color=c, label=f"{mode} (per step)")
            ax2.plot(d["cores"], d["eff_step"],   m+'--', color=c, label=f"{mode} (per step)")
        # 理想线
        ax1.plot([1, MAX_CORES], [1, MAX_CORES], ":", color="gray")
        ax2.axhline(1.0, linestyle=":", color="gray")
        ax1.set(xlabel="Cores", ylabel="Speedup", title="Strong Scaling Speedup")
        ax2.set(xlabel="Cores", ylabel="Efficiency", title="Strong Scaling Efficiency")
        ax1.grid(True, linestyle=":"); ax2.grid(True, linestyle=":")
        ax1.legend(); ax2.legend()
        fig.suptitle(f"Strong Scaling (Global Grid {STRONG_NX}x{STRONG_NY})", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "strong_scaling.png"), dpi=200, bbox_inches="tight")
        print("Saved: strong_scaling.png")

    # ---------- 绘制 Weak Scaling ----------
    weak_path = os.path.join(OUTPUT_DIR, "weak_scaling.csv")
    data_w = load_data(weak_path)
    if data_w:
        fig, ax = plt.subplots(figsize=(6, 4))
        styles = {"Pure_OMP": ("o", "darkorange"), "Pure_MPI": ("s", "teal")}
        for mode, (m, c) in styles.items():
            d = data_w[mode]
            # 总时间效率（实线）
            ax.plot(d["cores"], d["eff_total"], m+'-', color=c, label=f"{mode} (total)")
            # 单步时间效率（虚线）
            ax.plot(d["cores"], d["eff_step"], m+'--', color=c, label=f"{mode} (per step)")
        ax.axhline(1.0, linestyle=":", color="gray")
        ax.set(xlabel="Cores", ylabel="Efficiency",
               title=f"Weak Scaling Efficiency\n(Base Workload {WEAK_BASE_NX}x{WEAK_BASE_NY} per core)")
        ax.grid(True, linestyle=":")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "weak_scaling.png"), dpi=200, bbox_inches="tight")
        print("Saved: weak_scaling.png")

    print("All combined scaling plots generated.")

def plot_hybrid_results():
    """[全新拆分出的独立画图函数] 专门绘制包含 MPI+OpenMP 混合模式以及 16核最佳配比的图表"""
    print("\n=== Generating Advanced Hybrid Parallel Optimization Plots ===")

    # 内部数据加载辅助函数
    def _load_and_process(path):
        if not os.path.exists(path): return None
        raw = {}
        with open(path, "r") as f:
            for row in csv.DictReader(f):
                m = row["mode"]
                if m not in raw: raw[m] = {"cores":[], "time":[], "iters":[], "loads":[]}
                raw[m]["cores"].append(int(row["cores"]))
                raw[m]["time"].append(float(row["time"]))
                raw[m]["iters"].append(int(row["iters"]))
                raw[m]["loads"].append(int(row["loads"]))
        
        # 寻找全局统一的 1 核运行基准时间
        t1, t1_step = None, None
        for m in ["Pure_MPI", "Pure_OMP"]:
            if m in raw and 1 in raw[m]["cores"]:
                idx = raw[m]["cores"].index(1)
                t1 = raw[m]["time"][idx]
                t1_step = raw[m]["time"][idx] / raw[m]["iters"][idx]
                break
        
        # 计算效率指标 (考虑负载变化 loads 和核心数 cores)
        for m in raw:
            d = raw[m]
            d["t_step"] = [t / i for t, i in zip(d["time"], d["iters"])]
            d["eff_total"] = [(t1 / t) * l / c for t, l, c in zip(d["time"], d["loads"], d["cores"])]
            d["eff_step"]  = [(t1_step / ts) * l / c for ts, l, c in zip(d["t_step"], d["loads"], d["cores"])]
        return raw

    styles = {"Pure_OMP": ("o", "darkorange"), "Pure_MPI": ("s", "teal"), "Hybrid (OMP=2)": ("^", "crimson")}

    # # ---------- 1. 强扩展性混合对比图 ----------
    # data_s = _load_and_process(os.path.join(OUTPUT_DIR, "strong_scaling.csv"))
    # if data_s:
    #     plt.figure(figsize=(7.5, 5.5))
    #     for mode, (m, c) in styles.items():
    #         if mode in data_s:
    #             d = data_s[mode]
    #             plt.plot(d["cores"], d["eff_total"], m+'--', color=c, alpha=0.35, label=f"{mode} (Total Time)")
    #             plt.plot(d["cores"], d["eff_step"],  m+'-',  color=c, linewidth=2, label=f"{mode} (Per Iteration)")
    #     plt.axhline(1.0, linestyle=":", color="gray", label="Ideal (100%)")
    #     plt.xlabel("Total Working Cores", fontsize=11)
    #     plt.ylabel("Parallel Efficiency", fontsize=11)
    #     plt.title(f"Strong Scaling Efficiency with Hybrid Mode\n(Global Grid: {STRONG_NX}x{STRONG_NY})", fontsize=12)
    #     plt.grid(True, linestyle=":")
    #     plt.legend(fontsize=9, loc="lower left")
    #     plt.savefig(os.path.join(OUTPUT_DIR, "strong_scaling_hybrid.png"), dpi=200, bbox_inches="tight")
    #     plt.close()
    #     print("Saved: strong_scaling_hybrid.png")

    # # ---------- 2. 弱扩展性混合对比图 ----------
    # data_w = _load_and_process(os.path.join(OUTPUT_DIR, "weak_scaling.csv"))
    # if data_w:
    #     plt.figure(figsize=(7.5, 5.5))
    #     for mode, (m, c) in styles.items():
    #         if mode in data_w:
    #             d = data_w[mode]
    #             plt.plot(d["cores"], d["eff_total"], m+'--', color=c, alpha=0.35, label=f"{mode} (Total Time)")
    #             plt.plot(d["cores"], d["eff_step"],  m+'-',  color=c, linewidth=2, label=f"{mode} (Per Iteration)")
    #     plt.axhline(1.0, linestyle=":", color="gray", label="Ideal (100%)")
    #     plt.xlabel("Total Working Cores", fontsize=11)
    #     plt.ylabel("Parallel Efficiency", fontsize=11)
    #     plt.title(f"Weak Scaling Efficiency with Hybrid Mode\n(Base Workload: {WEAK_BASE_NX}x{WEAK_BASE_NY} per core)", fontsize=12)
    #     plt.grid(True, linestyle=":")
    #     plt.legend(fontsize=9, loc="lower left")
    #     plt.savefig(os.path.join(OUTPUT_DIR, "weak_scaling_hybrid.png"), dpi=200, bbox_inches="tight")
    #     plt.close()
    #     print("Saved: weak_scaling_hybrid.png")

    # ---------- 3. 固定 8 核不同配比检验柱状图 ----------
    mix_path = os.path.join(OUTPUT_DIR, "hybrid_16cores_mix.csv")
    if os.path.exists(mix_path):
        configs, total_times, step_times = [], [], []
        with open(mix_path, "r") as f:
            for row in csv.DictReader(f):
                configs.append(row["config"])
                total_times.append(float(row["total_time"]))
                step_times.append(float(row["per_step_time"]) * 1000) # 转换为毫秒(ms)展示
                
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
        x = np.arange(len(configs))
        colors = ["darkorange", "chocolate", "indianred", "teal"]
        
        # 左面板：总执行时间
        bars1 = ax1.bar(x, total_times, color=colors, width=0.45, edgecolor='black', alpha=0.8)
        ax1.set_ylabel("Total Wall Time (seconds)", fontsize=11)
        ax1.set_title("Total Execution Time (Lower is Better)", fontsize=11)
        ax1.set_xticks(x); ax1.set_xticklabels(configs, fontsize=7)
        ax1.grid(True, axis='y', linestyle=":")
        for bar in bars1:
            ax1.annotate(f'{bar.get_height():.2f}s', (bar.get_x() + bar.get_width()/2, bar.get_height()), ha='center', va='bottom', fontsize=9)

        # 右面板：单步平均时间
        bars2 = ax2.bar(x, step_times, color=colors, width=0.45, edgecolor='black', alpha=0.8)
        ax2.set_ylabel("Per-Iteration Time (milliseconds)", fontsize=11)
        ax2.set_title("Single Iteration Performance (Lower is Better)", fontsize=11)
        ax2.set_xticks(x); ax2.set_xticklabels(configs, fontsize=7)
        ax2.grid(True, axis='y', linestyle=":")
        for bar in bars2:
            ax2.annotate(f'{bar.get_height():.3f}ms', (bar.get_x() + bar.get_width()/2, bar.get_height()), ha='center', va='bottom', fontsize=9)

        plt.suptitle("Performance Breakdown at Fixed Total 16 Cores (Grid: 2048x2048)", fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "hybrid_16cores_comparison.png"), dpi=200, bbox_inches="tight")
        plt.close()
        print("Saved: hybrid_16cores_comparison.png")

if __name__ == "__main__":
    # 执行测试
    test_strong_scaling()
    test_weak_scaling()
    test_hybrid_mix_at_16_cores()
    # 绘制曲线
    plot_results()
    plot_hybrid_results()
    print("\nAll testing and plotting completed successfully!")