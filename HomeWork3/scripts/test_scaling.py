#!/usr/bin/env python3
import os
import subprocess
import re
import csv
import numpy as np
import matplotlib.pyplot as plt

EXECUTABLE = "bin/laplace_solver"
OUTPUT_DIR = "data/"
MAX_CORES = 8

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
    cmd = ["mpirun", "-np", str(mpi_num)]
    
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
    for t in [1, 2, 4, 8]:
        t_wall, iters = run_cmd(mpi_num=1, omp_num=t, nx=STRONG_NX, ny=STRONG_NY)
        if t_wall:
            results.append({"mode": "Pure_OMP", "cores": t, "mpi": 1, "omp": t, "time": t_wall})

    # 2. 纯 MPI 扩展性 (1 OMP 线程, 进程数 1~MAX_CORES)
    # 显式指定 px, py 确保 2D 分割
    mpi_configs = [
        {"p": 1, "px": 1, "py": 1},
        {"p": 2, "px": 2, "py": 1},
        {"p": 4, "px": 2, "py": 2},
        {"p": 8, "px": 4, "py": 2},
    ]
    for cfg in mpi_configs:
        t_wall, iters = run_cmd(mpi_num=cfg["p"], omp_num=1, nx=STRONG_NX, ny=STRONG_NY, px=cfg["px"], py=cfg["py"])
        if t_wall:
            results.append({"mode": "Pure_MPI", "cores": cfg["p"], "mpi": cfg["p"], "omp": 1, "time": t_wall})

    # 保存数据到 CSV
    csv_path = os.path.join(OUTPUT_DIR, "strong_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "cores", "mpi", "omp", "time"])
        writer.writeheader()
        writer.writerows(results)
    return results

def test_weak_scaling():
    """测试弱扩展性 (Weak Scaling)"""
    print("\n=== Starting Weak Scaling Tests ===")
    results = []
    
    # 1. 纯 OpenMP 弱扩展性：网格仅在 X 方向随线程数成比例变大
    for t in [1, 2, 4, 8]:
        nx = WEAK_BASE_NX * t
        ny = WEAK_BASE_NY
        t_wall, _ = run_cmd(mpi_num=1, omp_num=t, nx=nx, ny=ny)
        if t_wall:
            results.append({"mode": "Pure_OMP", "cores": t, "mpi": 1, "omp": t, "time": t_wall})
            
    # 2. 纯 MPI 弱扩展性：网格随着 2D 拓扑形状等比例变大
    mpi_configs = [
        {"p": 1, "px": 1, "py": 1, "scale_x": 1, "scale_y": 1},
        {"p": 2, "px": 2, "py": 1, "scale_x": 2, "scale_y": 1},
        {"p": 4, "px": 2, "py": 2, "scale_x": 2, "scale_y": 2},
        {"p": 8, "px": 4, "py": 2, "scale_x": 4, "scale_y": 2},
    ]
    for cfg in mpi_configs:
        nx = WEAK_BASE_NX * cfg["scale_x"]
        ny = WEAK_BASE_NY * cfg["scale_y"]
        t_wall, _ = run_cmd(mpi_num=cfg["p"], omp_num=1, nx=nx, ny=ny, px=cfg["px"], py=cfg["py"])
        if t_wall:
            results.append({"mode": "Pure_MPI", "cores": cfg["p"], "mpi": cfg["p"], "omp": 1, "time": t_wall})

    # 保存数据
    csv_path = os.path.join(OUTPUT_DIR, "weak_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "cores", "mpi", "omp", "time"])
        writer.writeheader()
        writer.writerows(results)
    return results

def plot_results():
    """读取 CSV 数据并生成标准的学术用图"""
    print("\n=== Generating Scaling Plots ===")
    
    # ---------- 绘制 Strong Scaling 图表 ----------
    strong_path = os.path.join(OUTPUT_DIR, "strong_scaling.csv")
    if os.path.exists(strong_path):
        data = {"Pure_OMP": {"cores": [], "speedup": [], "eff": []}, 
                "Pure_MPI": {"cores": [], "speedup": [], "eff": []}}
        
        # 寻找基准 T1 时间 (单核运行时间)
        t1_omp = None
        t1_mpi = None
        
        with open(strong_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            for row in rows:
                if int(row["cores"]) == 1:
                    t1_omp = float(row["time"]) if row["mode"] == "Pure_OMP" else t1_omp
                    t1_mpi = float(row["time"]) if row["mode"] == "Pure_MPI" else t1_mpi
            
            for row in rows:
                mode = row["mode"]
                cores = int(row["cores"])
                t_wall = float(row["time"])
                t1 = t1_omp if mode == "Pure_OMP" else t1_mpi
                
                speedup = t1 / t_wall
                efficiency = speedup / cores
                
                data[mode]["cores"].append(cores)
                data[mode]["speedup"].append(speedup)
                data[mode]["eff"].append(efficiency)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        
        # 左图：Speedup
        ax1.plot(data["Pure_OMP"]["cores"], data["Pure_OMP"]["speedup"], "o-", label="Pure OpenMP", color="darkorange")
        ax1.plot(data["Pure_MPI"]["cores"], data["Pure_MPI"]["speedup"], "s-", label="Pure MPI (2D Block)", color="teal")
        ax1.plot([1, MAX_CORES], [1, MAX_CORES], "--", label="Ideal Linear", color="gray")
        ax1.set_xlabel("Number of Cores")
        ax1.set_ylabel("Speedup")
        ax1.set_title("Strong Scaling: Speedup")
        ax1.grid(True, linestyle=":")
        ax1.legend()
        
        # 右图：Efficiency
        ax2.plot(data["Pure_OMP"]["cores"], data["Pure_OMP"]["eff"], "o-", label="Pure OpenMP", color="darkorange")
        ax2.plot(data["Pure_MPI"]["cores"], data["Pure_MPI"]["eff"], "s-", label="Pure MPI (2D Block)", color="teal")
        ax2.axhline(y=1.0, linestyle="--", color="gray", label="Ideal (100%)")
        ax2.set_xlabel("Number of Cores")
        ax2.set_ylabel("Parallel Efficiency")
        ax2.set_ylim(0, 1.1)
        ax2.set_title("Strong Scaling: Efficiency")
        ax2.grid(True, linestyle=":")
        ax2.legend()
        
        plt.suptitle(f"Strong Scaling Analysis (Global Grid: {STRONG_NX}x{STRONG_NY})", fontsize=14)
        plt.savefig(os.path.join(OUTPUT_DIR, "strong_scaling.png"), dpi=200, bbox_inches="tight")
        print("Saved: strong_scaling.png")

    # ---------- 绘制 Weak Scaling 图表 ----------
    weak_path = os.path.join(OUTPUT_DIR, "weak_scaling.csv")
    if os.path.exists(weak_path):
        plt.figure(figsize=(7, 5))
        modes = {"Pure_OMP": {"cores": [], "eff": []}, "Pure_MPI": {"cores": [], "eff": []}}
        
        with open(weak_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            t1_omp = next(float(r["time"]) for r in rows if r["mode"] == "Pure_OMP" and int(r["cores"]) == 1)
            t1_mpi = next(float(r["time"]) for r in rows if r["mode"] == "Pure_MPI" and int(r["cores"]) == 1)
            
            for row in rows:
                mode = row["mode"]
                cores = int(row["cores"])
                t_wall = float(row["time"])
                t1 = t1_omp if mode == "Pure_OMP" else t1_mpi
                
                # 弱扩展性效率公式: Efficiency = T1 / Tp
                efficiency = t1 / t_wall
                modes[mode]["cores"].append(cores)
                modes[mode]["eff"].append(efficiency)
                
        plt.plot(modes["Pure_OMP"]["cores"], modes["Pure_OMP"]["eff"], "o-", label="Pure OpenMP", color="darkorange")
        plt.plot(modes["Pure_MPI"]["cores"], modes["Pure_MPI"]["eff"], "s-", label="Pure MPI (2D Block)", color="teal")
        plt.axhline(y=1.0, linestyle="--", color="gray", label="Ideal (100%)")
        plt.xlabel("Number of Cores")
        plt.ylabel("Parallel Efficiency (T1 / Tp)")
        plt.ylim(0, 1.1)
        plt.title(f"Weak Scaling: Efficiency\n(Base Workload: {WEAK_BASE_NX}x{WEAK_BASE_NY} per core)")
        plt.grid(True, linestyle=":")
        plt.legend()
        plt.savefig(os.path.join(OUTPUT_DIR, "weak_scaling.png"), dpi=200, bbox_inches="tight")
        print("Saved: weak_scaling.png")

if __name__ == "__main__":
    # 执行测试
    test_strong_scaling()
    test_weak_scaling()
    # 绘制曲线
    plot_results()
    print("\nAll testing and plotting completed successfully!")