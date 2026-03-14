# Parallel Programming Performance Analysis

This project benchmarks the performance of serial vs. parallel processing using Python's `multiprocessing` library. The primary goal is to analyze **Speedup** and **Efficiency** in a real-world computational task (Linear Regression prediction).

## Project Goal
The focus of this study is not data analysis, but rather understanding how parallel computing scales with different CPU core counts. It demonstrates the trade-offs between computational gains and the overhead introduced by process management.

## Key Concepts
- **Serial Execution:** Baseline performance using a single process.
- **Parallel Execution:** Distributing the workload across 4, 8, and 16 cores.
- **Speedup ($):** The ratio of serial execution time to parallel execution time ( = T_{serial} / T_{parallel}$).
- **Efficiency ($):** Measures how effectively the hardware resources are utilized ( = S / P$, where $ is the number of processors).

## Performance Insight
Parallel processing is not always faster. For smaller datasets or simpler tasks, the **overhead** of creating processes, copying memory, and Inter-Process Communication (IPC) can outweigh the benefits of distribution. This project illustrates these bottlenecks when scaling from 1 to 16 cores.

## Prerequisites
```bash
pip install pandas numpy matplotlib
```

## Usage
```bash
python3 parallelProg.py
```

---
*Developed for educational purposes to study parallel computing principles.*