#!/usr/bin/env python3
"""
Python script to call the generated program and perform timing tests.
"""

import subprocess
import re
import sys
import os

def run_matmul_and_extract_time(m_value):
    """
    Run the program with given m parameter and extract the timing results from output.
    
    Args:
        m_value (int): The m parameter value to pass to the program
    
    Returns:
        tuple: (blas_time, ijk_time, ikj_time) in seconds, or (None, None, None) if parsing failed
    """
    # Path to the executable
    program_path = os.path.join(os.path.dirname(__file__), '..', 'bin', 'mut_performance')
    
    # Command to run
    cmd = [program_path, '-m', str(m_value)]
    
    try:
        # Run the program and capture output
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=1500)  # 5 minute timeout
        
        # Parse the output for timing information
        output = result.stdout
        
        # Use regex to find the timing lines
        blas_time_match = re.search(r'Average BLAS Time:\s*([0-9.]+)', output)
        ijk_time_match = re.search(r'Average i-j-k Time:\s*([0-9.]+)', output)
        ikj_time_match = re.search(r'Average i-k-j Time:\s*([0-9.]+)', output)
        
        if blas_time_match and ijk_time_match and ikj_time_match:
            blas_time = float(blas_time_match.group(1))
            ijk_time = float(ijk_time_match.group(1))
            ikj_time = float(ikj_time_match.group(1))
            
            print(f"m={m_value}: BLAS Time = {blas_time:.8f} seconds, i-j-k Time = {ijk_time:.8f} seconds, i-k-j Time = {ikj_time:.8f} seconds")
            
            return blas_time, ijk_time, ikj_time
        else:
            print(f"Warning: Could not parse timing information for m={m_value}")
            print("Program output:")
            print(output)
            return None, None, None
        
    except subprocess.CalledProcessError as e:
        print(f"Error running program with m={m_value}: {e}")
        print(f"stderr: {e.stderr}")
        return None, None, None
    except subprocess.TimeoutExpired:
        print(f"Program timed out for m={m_value}")
        return None, None, None

def run_pi_test(n_samples, n_procs=1):
    """
    Run pi calculater.
    Run pi_serial when n_procs = 1; run mpirun -np n_procs pi_mpi when n_procs > 1
    """
    bin_dir = os.path.join(os.path.dirname(__file__), '..', 'bin')
    
    if n_procs == 1:
        cmd = [os.path.join(bin_dir, 'pi_serial'), str(n_samples)]
    else:
        cmd = ['mpirun', '--use-hwthread-cpus', '-np', str(n_procs), os.path.join(bin_dir, 'pi_mpi'), str(n_samples)]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        output = result.stdout
        
        # matching output：Pi: 3.141593 | Time: 0.123456 s
        pi_match = re.search(r'Pi:\s*([0-9.]+)', output)
        time_match = re.search(r'Time:\s*([0-9.]+)', output)
        
        if pi_match and time_match:
            return float(pi_match.group(1)), float(time_match.group(1))
        return None, None
    except Exception as e:
        print(f"Error: {e}")
        return None, None


def main():
    """
    Main function to run timing tests for different m values.
    """
    if len(sys.argv) < 2:
        print("Usage: python time_test.py <m_value1> [m_value2] ...")
        print("Example: python time_test.py 100 200 500 1000")
        sys.exit(1)
    
    m_values = [int(arg) for arg in sys.argv[1:]]
    
    print("Running timing tests...")
    print("=" * 50)
    
    results = []
    for m in m_values:
        times = run_matmul_and_extract_time(m)
        if times[0] is not None:
            results.append((m, times[0], times[1], times[2]))
    
    print("=" * 50)
    print("Summary:")
    for m, blas_time, ijk_time, ikj_time in results:
        print(f"m={m}: BLAS={blas_time:.8f}s, i-j-k={ijk_time:.8f}s, i-k-j={ikj_time:.8f}s")

if __name__ == "__main__":
    main()