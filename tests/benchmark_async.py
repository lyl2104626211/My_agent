"""Benchmark: 串行 vs 异步并行搜索性能对比"""
from dotenv import load_dotenv; load_dotenv()
import sys, asyncio, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.builtin.search import SearchTool
from tools.builtin.calculator import CalculatorTool
from tools.registry import ToolExecutor
from tools.async_tool_executor import AsyncToolExecutor

QUERIES = [
    "Beijing population 2024",
    "Shanghai GDP 2024",
    "Shenzhen weather today",
    "Tokyo capital of Japan",
    "Seoul population 2024",
    "Singapore area size",
    "Bangkok tourism",
    "Mumbai population",
]


# ===== 1. 串行搜索 =====
def bench_serial():
    reg = ToolExecutor()
    reg.register_tool(SearchTool(backend="serpapi"))
    t0 = time.perf_counter()
    results = [reg.execute_tool("search", q) for q in QUERIES]
    elapsed = time.perf_counter() - t0
    ok = sum(1 for r in results if r.success)
    return elapsed, ok


# ===== 2. 异步并行搜索 =====
async def bench_parallel(workers: int):
    reg = ToolExecutor()
    reg.register_tool(SearchTool(backend="serpapi"))
    tasks = [{"tool_name": "search", "input_data": q} for q in QUERIES]
    t0 = time.perf_counter()
    async with AsyncToolExecutor(reg, max_workers=workers) as ex:
        results = await ex.execute_tools_parallel(tasks)
    elapsed = time.perf_counter() - t0
    ok = sum(1 for r in results if r.success)
    return elapsed, ok


# ===== 3. 混合 IO+CPU 串行 =====
MIXED = [
    {"tool_name": "search",    "input_data": "Beijing weather"},
    {"tool_name": "calculator", "input_data": "11111 * 22222"},
    {"tool_name": "search",    "input_data": "Shanghai GDP"},
    {"tool_name": "calculator", "input_data": "33333 * 44444"},
    {"tool_name": "search",    "input_data": "Shenzhen tech"},
    {"tool_name": "calculator", "input_data": "55555 * 66666"},
]


def bench_serial_mixed():
    reg = ToolExecutor()
    reg.register_tool(SearchTool(backend="serpapi"))
    reg.register_tool(CalculatorTool())
    t0 = time.perf_counter()
    results = [reg.execute_tool(t["tool_name"], t["input_data"]) for t in MIXED]
    elapsed = time.perf_counter() - t0
    return elapsed, results


async def bench_parallel_mixed():
    reg = ToolExecutor()
    reg.register_tool(SearchTool(backend="serpapi"))
    reg.register_tool(CalculatorTool())
    t0 = time.perf_counter()
    async with AsyncToolExecutor(reg, max_workers=6) as ex:
        results = await ex.execute_tools_parallel(MIXED)
    elapsed = time.perf_counter() - t0
    return elapsed, results


# ============================
if __name__ == "__main__":
    print("=" * 60)
    print("BENCHMARK: Serial vs Async Parallel (8 SerpApi queries)")
    print("=" * 60)

    # ---------- 串行 ----------
    print("\n[1] Serial (one by one)...")
    t_serial, ok_serial = bench_serial()
    print(f"     time: {t_serial:.2f}s  |  {ok_serial}/{len(QUERIES)} ok")

    # ---------- 异步 不同 worker 数 ----------
    for workers in [2, 4, 8]:
        print(f"\n[2] Async parallel (max_workers={workers})...")
        t_para, ok_para = asyncio.run(bench_parallel(workers))
        speedup = t_serial / t_para
        print(f"     time: {t_para:.2f}s  |  {ok_para}/{len(QUERIES)} ok  |  speedup: {speedup:.1f}x")

    # ---------- 混合 ----------
    print(f"\n{'='*60}")
    print("BONUS: Mixed IO (search) + CPU (calculator)")
    print("=" * 60)

    t_s, results_s = bench_serial_mixed()
    print(f"\nSerial:   {t_s:.2f}s")

    t_p, results_p = asyncio.run(bench_parallel_mixed())
    speedup = t_s / t_p
    print(f"Parallel: {t_p:.2f}s  (speedup: {speedup:.1f}x)")

    for i, r in enumerate(results_p):
        s = "OK" if r.success else "FAIL"
        preview = r.output[:60].replace("\n", " ")
        print(f"  [{i}] {s} | {MIXED[i]['tool_name']:10} -> {preview}...")

    # ---------- 总结 ----------
    t_para_best = asyncio.run(bench_parallel(8))[0]
    print(f"\n{'='*60}")
    print(f"SUMMARY:")
    print(f"  8x search serial:       {t_serial:.2f}s")
    print(f"  8x search parallel(8):  {t_para_best:.2f}s  (speedup: {t_serial/t_para_best:.1f}x)")
    print(f"  mixed IO+CPU serial:    {t_s:.2f}s")
    print(f"  mixed IO+CPU parallel:  {t_p:.2f}s  (speedup: {speedup:.1f}x)")
    print("=" * 60)
