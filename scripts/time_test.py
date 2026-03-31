#!/usr/bin/env python3
"""
Python script to call the generated program and perform timing tests.
"""

import subprocess
import re
import sys
import os

def run_program_and_extract_times_m(m_value):
    """
    Run the program with given m parameter and extract the timing results from output.
    
    Args:
        m_value (int): The m parameter value to pass to the program
    
    Returns:
        tuple: (blas_time, naive_time) in seconds, or (None, None) if parsing failed
    """
    # Path to the executable
    program_path = os.path.join(os.path.dirname(__file__), '..', 'bin', 'program')
    
    # Command to run
    cmd = [program_path, '-m', str(m_value)]
    
    try:
        # Run the program and capture output
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)  # 5 minute timeout
        
        # Parse the output for timing information
        output = result.stdout
        
        # Use regex to find the timing lines
        blas_time_match = re.search(r'Average BLAS Time:\s*([0-9.]+)', output)
        naive_time_match = re.search(r'Average Naive Time:\s*([0-9.]+)', output)
        
        if blas_time_match and naive_time_match:
            blas_time = float(blas_time_match.group(1))
            naive_time = float(naive_time_match.group(1))
            
            print(f"m={m_value}: BLAS Time = {blas_time:.8f} seconds, Naive Time = {naive_time:.8f} seconds")
            
            return blas_time, naive_time
        else:
            print(f"Warning: Could not parse timing information for m={m_value}")
            print("Program output:")
            print(output)
            return None, None
        
    except subprocess.CalledProcessError as e:
        print(f"Error running program with m={m_value}: {e}")
        print(f"stderr: {e.stderr}")
        return None, None
    except subprocess.TimeoutExpired:
        print(f"Program timed out for m={m_value}")
        return None, None

def run_program_and_extract_times_r(r_value):
    """
    Run the program with given r parameter and extract the timing results from output.

    Args:
        r_value (int): The r parameter value to pass to the program
    
    Returns:
        tuple: (QR_time, DC_time) in seconds, or (None, None) if parsing failed
    """
    # Path to the executable
    program_path = os.path.join(os.path.dirname(__file__), '..', 'bin', 'program')
    
    # Command to run
    cmd = [program_path, '-r', str(r_value)]
    
    try:
        # Run the program and capture output
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)  # 5 minute timeout
        
        # Parse the output for timing information
        output = result.stdout
        
        # Use regex to find the timing lines
        QR_match = re.search(r'Average Lapack QR decomposition Time:\s*([0-9.]+)', output)
        DC_match = re.search(r'Average Lapack Divide & Conquer Time:\s*([0-9.]+)', output)
        
        if QR_match and DC_match:
            QR_time = float(QR_match.group(1))
            DC_time = float(DC_match.group(1))
            
            print(f"r={r_value}: QR Time = {QR_time:.8f} seconds, DC Time = {DC_time:.8f} seconds")
            
            return QR_time, DC_time
        else:
            print(f"Warning: Could not parse timing information for r={r_value}")
            print("Program output:")
            print(output)
            return None, None
        
    except subprocess.CalledProcessError as e:
        print(f"Error running program with r={r_value}: {e}")
        print(f"stderr: {e.stderr}")
        return None, None
    except subprocess.TimeoutExpired:
        print(f"Program timed out for r={r_value}")
        return None, None

def run_program_and_extract_times_c(c_value):
    """
    Run the program with given c parameter and extract the timing results from output.

    Args:
        c_value (int): The c parameter value to pass to the program
    
    Returns:
        tuple: (QR_time, DC_time) in seconds, or (None, None) if parsing failed
    """
    # Path to the executable
    program_path = os.path.join(os.path.dirname(__file__), '..', 'bin', 'program')
    
    # Command to run
    cmd = [program_path, '-c', str(c_value)]
    
    try:
        # Run the program and capture output
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)  # 5 minute timeout
        
        # Parse the output for timing information
        output = result.stdout
        
        # Use regex to find the timing lines
        QR_match = re.search(r'Average Lapack QR decomposition Time:\s*([0-9.]+)', output)
        DC_match = re.search(r'Average Lapack Divide & Conquer Time:\s*([0-9.]+)', output)
        
        if QR_match and DC_match:
            QR_time = float(QR_match.group(1))
            DC_time = float(DC_match.group(1))
            
            print(f"c={c_value}: QR Time = {QR_time:.8f} seconds, DC Time = {DC_time:.8f} seconds")
            
            return QR_time, DC_time
        else:
            print(f"Warning: Could not parse timing information for c={c_value}")
            print("Program output:")
            print(output)
            return None, None
        
    except subprocess.CalledProcessError as e:
        print(f"Error running program with c={c_value}: {e}")
        print(f"stderr: {e.stderr}")
        return None, None
    except subprocess.TimeoutExpired:
        print(f"Program timed out for c={c_value}")
        return None, None

def run_program_and_extract_times_f(f_value):
    """
    Run the program with given f parameter and extract the timing results from output.

    Args:
        f_value (int): The f parameter value to pass to the program
    
    Returns:
        Average_time (float): The average time in seconds for the operation, or None if parsing failed
    """
    # Path to the executable
    program_path = os.path.join(os.path.dirname(__file__), '..', 'bin', 'program')
    
    # Command to run
    cmd = [program_path, '-f', str(f_value)]
    
    try:
        # Run the program and capture output
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)  # 5 minute timeout
        
        # Parse the output for timing information
        output = result.stdout
        
        # Use regex to find the timing lines
        time_match = re.search(r'Average Time:\s*([0-9.]+)', output)
        
        if time_match:
            average_time = float(time_match.group(1))
            
            print(f"f={f_value}: Average Time = {average_time:.8f} seconds")
            
            return average_time
        else:
            print(f"Warning: Could not parse timing information for f={f_value}")
            print("Program output:")
            print(output)
            return None
        
    except subprocess.CalledProcessError as e:
        print(f"Error running program with f={f_value}: {e}")
        print(f"stderr: {e.stderr}")
        return None
    except subprocess.TimeoutExpired:
        print(f"Program timed out for f={f_value}")
        return None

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
        times = run_program_and_extract_times_m(m)
        if times[0] is not None:
            results.append((m, times[0], times[1]))
    
    print("=" * 50)
    print("Summary:")
    for m, blas_time, naive_time in results:
        print(f"m={m}: BLAS={blas_time:.8f}s, Naive={naive_time:.8f}s")

if __name__ == "__main__":
    main()