import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================
# 0. 設定與讀取資料（Task 1: Dataset Exploration）
# ==========================================
file_path = "./alibaba-trace-2017/server_usage.csv"

# 請依你實際下載資料集的 schema.csv 確認欄位名稱與順序
col_names = [
    "timestamp",
    "machine_id",
    "cpu_util",
    "mem_util",
    "col4",
    "col5",
    "col6",
    "col7",
]

# 先以 nrows=50000 測試流程；確認無誤後可改讀完整檔案或使用 chunksize
df = pd.read_csv(file_path, header=None, names=col_names, nrows=50000)

# 將核心欄位轉為數值型態，無法轉為數值的資料轉為 NaN
for col in ["timestamp", "cpu_util", "mem_util"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("=== [Task 1] Schema 與前 5 筆樣本 ===")
print(df.dtypes)
print(df.head(5).to_string())

print("\n=== [Task 1] 遺失值與資料品質檢查 ===")
missing_df = pd.DataFrame({
    "missing_count": df[["timestamp", "machine_id", "cpu_util", "mem_util"]].isnull().sum(),
    "missing_pct": (
        df[["timestamp", "machine_id", "cpu_util", "mem_util"]].isnull().mean() * 100
    ).round(4),
})
print(missing_df)

invalid_cpu = df[(df["cpu_util"] < 0) | (df["cpu_util"] > 100)]
invalid_mem = df[(df["mem_util"] < 0) | (df["mem_util"] > 100)]
print(f"CPU 超出 [0, 100] 筆數: {len(invalid_cpu)}")
print(f"Memory 超出 [0, 100] 筆數: {len(invalid_mem)}")

# 清理缺少核心數值或超出合理百分比範圍的紀錄
clean_df = df.dropna(subset=["timestamp", "machine_id", "cpu_util", "mem_util"]).copy()
clean_df = clean_df[
    (clean_df["cpu_util"].between(0, 100)) & (clean_df["mem_util"].between(0, 100))
]

min_ts = clean_df["timestamp"].min()
max_ts = clean_df["timestamp"].max()
print(f"\n清理後有效筆數: {len(clean_df)}")
print(f"不重複機器數: {clean_df['machine_id'].nunique()}")
print(f"時間戳記範圍: {min_ts} ~ {max_ts}（跨度: {max_ts - min_ts} 秒）")

# ==========================================
# 1. CPU 與記憶體關聯性分析（Task 3 輔助分析）
# ==========================================
overall_corr = clean_df["cpu_util"].corr(clean_df["mem_util"])
print(f"\n=== [Task 3] CPU 與記憶體整體 Pearson 相關係數: {overall_corr:.4f} ===")

time_summary = clean_df.groupby("timestamp")[["cpu_util", "mem_util"]].mean()
top_peaks = time_summary.sort_values(by="cpu_util", ascending=False).head(5)
print("\n平均 CPU 使用率最高的 5 個時間點：")
print(top_peaks)

peak_timestamps = top_peaks.index
peak_df = clean_df[clean_df["timestamp"].isin(peak_timestamps)]
peak_corr = peak_df["cpu_util"].corr(peak_df["mem_util"])
print(f"高峰時段（前 5 個 timestamp）CPU 與記憶體相關係數: {peak_corr:.4f}")

# --- 圖表 1：CPU vs. Memory 散布圖 ---
plt.figure(figsize=(8, 6))
plt.scatter(
    clean_df["cpu_util"],
    clean_df["mem_util"],
    alpha=0.2,
    s=10,
    label="All Valid Records",
)
plt.scatter(
    peak_df["cpu_util"],
    peak_df["mem_util"],
    alpha=0.5,
    s=15,
    color="red",
    label="Top 5 CPU Peak Timestamps",
)
plt.title("CPU Utilization vs. Memory Utilization Across Records")
plt.xlabel("CPU Utilization (%)")
plt.ylabel("Memory Utilization (%)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("cpu_vs_mem_scatter.png", dpi=150)
plt.close()
print("已儲存圖表：cpu_vs_mem_scatter.png")

# ==========================================
# 2. 各機器彙整與利用率分級（Task 2 & Task 4）
# ==========================================
machine_summary = clean_df.groupby("machine_id")[["cpu_util", "mem_util"]].agg(
    ["count", "mean", "std", "max"]
)
print("\n=== [Task 2] 各機器統計摘要（前 10 台） ===")
print(machine_summary.head(10).to_string())

machine_means = clean_df.groupby("machine_id")[["cpu_util", "mem_util"]].mean()
print("\n=== 跨機器平均利用率分佈摘要 ===")
print(machine_means.describe().to_string())


def classify_util(val):
    if val < 30:
        return "Low (<30%)"
    elif val < 60:
        return "Medium (30%-60%)"
    else:
        return "High (>=60%)"


categories = ["Low (<30%)", "Medium (30%-60%)", "High (>=60%)"]

machine_means["cpu_level"] = machine_means["cpu_util"].apply(classify_util)
machine_means["mem_level"] = machine_means["mem_util"].apply(classify_util)

print("\n=== [Task 4] 機器平均 CPU 利用率等級分佈 ===")
print(machine_means["cpu_level"].value_counts())

print("\n=== [Task 4] 機器平均記憶體利用率等級分佈 ===")
print(machine_means["mem_level"].value_counts())

# --- 圖表 2：跨機器平均 CPU 與記憶體直方圖 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(
    machine_means["cpu_util"],
    bins=30,
    color="steelblue",
    edgecolor="black",
    alpha=0.8,
)
axes[0].set_title("Distribution of Mean CPU Utilization Across Machines")
axes[0].set_xlabel("Mean CPU Utilization (%)")
axes[0].set_ylabel("Number of Machines")

axes[1].hist(
    machine_means["mem_util"],
    bins=30,
    color="darkorange",
    edgecolor="black",
    alpha=0.8,
)
axes[1].set_title("Distribution of Mean Memory Utilization Across Machines")
axes[1].set_xlabel("Mean Memory Utilization (%)")
axes[1].set_ylabel("Number of Machines")

plt.tight_layout()
plt.savefig("cpu_mem_histograms.png", dpi=150)
plt.close()
print("已儲存圖表：cpu_mem_histograms.png")

# --- 圖表 3：叢集整體平均 CPU 與記憶體時間序列 ---
plt.figure(figsize=(10, 5))
plt.plot(
    time_summary.index,
    time_summary["cpu_util"],
    label="Mean CPU Utilization (%)",
    marker="o",
    markersize=3,
)
plt.plot(
    time_summary.index,
    time_summary["mem_util"],
    label="Mean Memory Utilization (%)",
    marker="s",
    markersize=3,
)
plt.title("Cluster-Wide Mean CPU & Memory Utilization Over Time")
plt.xlabel("Timestamp (seconds)")
plt.ylabel("Utilization (%)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("utilization_timeseries.png", dpi=150)
plt.close()
print("已儲存圖表：utilization_timeseries.png")

# --- 圖表 4：三類代表性機器比較 ---
min_samples = 5
valid_stats = machine_summary[machine_summary[("cpu_util", "count")] >= min_samples]
target_stats = valid_stats if not valid_stats.empty else machine_summary

busy_id = target_stats[("cpu_util", "mean")].idxmax()
idle_id = target_stats[("cpu_util", "mean")].idxmin()
var_id = target_stats[("cpu_util", "std")].idxmax()

plt.figure(figsize=(10, 5))
for m_id, label in [
    (busy_id, f"Consistently Busy / High Mean (ID: {busy_id})"),
    (idle_id, f"Mostly Idle / Low Mean (ID: {idle_id})"),
    (var_id, f"Highly Variable / High Std (ID: {var_id})"),
]:
    sub = clean_df[clean_df["machine_id"] == m_id].sort_values("timestamp")
    plt.plot(sub["timestamp"], sub["cpu_util"], label=label, marker=".")

plt.title("CPU Utilization Comparison of Selected Representative Machines")
plt.xlabel("Timestamp (seconds)")
plt.ylabel("CPU Utilization (%)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("selected_machines_comparison.png", dpi=150)
plt.close()
print("已儲存圖表：selected_machines_comparison.png")

# --- 圖表 5：資源不平衡等級分布長條圖 ---
cpu_counts = [
    machine_means["cpu_level"].value_counts().get(c, 0) for c in categories
]
mem_counts = [
    machine_means["mem_level"].value_counts().get(c, 0) for c in categories
]

x = np.arange(len(categories))
width = 0.35
plt.figure(figsize=(8, 5))
plt.bar(x - width / 2, cpu_counts, width=width, label="CPU")
plt.bar(x + width / 2, mem_counts, width=width, label="Memory")
plt.xticks(x, categories)
plt.title("Machine Count by Resource Utilization Category")
plt.xlabel("Utilization Level")
plt.ylabel("Number of Machines")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("imbalance_categories.png", dpi=150)
plt.close()
print("已儲存圖表：imbalance_categories.png")

# ==========================================
# 3. 跨時間狀態轉換分析與熱力圖（Task 4）
# ==========================================
# 依每台機器的時間順序，計算相鄰紀錄間的 CPU 狀態轉換（t -> t+1）
sorted_df = clean_df.sort_values(["machine_id", "timestamp"]).copy()
sorted_df["cpu_state"] = sorted_df["cpu_util"].apply(classify_util)
sorted_df["next_cpu_state"] = sorted_df.groupby("machine_id")["cpu_state"].shift(-1)

transitions_df = sorted_df.dropna(subset=["next_cpu_state"]).copy()

# 轉換次數矩陣（列：前一狀態 Current State；欄：下一狀態 Next State）
transition_counts = pd.crosstab(
    index=pd.Categorical(transitions_df["cpu_state"], categories=categories),
    columns=pd.Categorical(transitions_df["next_cpu_state"], categories=categories),
    rownames=["Current CPU State (t)"],
    colnames=["Next CPU State (t+1)"],
    dropna=False,
)

# 列正規化轉換比例（%）：在目前狀態下，下一步轉移到各狀態的百分比
row_sums = transition_counts.sum(axis=1).replace(0, np.nan)
transition_probs = (transition_counts.div(row_sums, axis=0) * 100).fillna(0)

print("\n=== [Task 4] CPU 狀態轉換次數矩陣 (t -> t+1) ===")
print(transition_counts.to_string())

print("\n=== [Task 4] CPU 狀態轉換比例矩陣 (%) ===")
print(transition_probs.round(2).to_string())

# --- 圖表 6：狀態轉換熱力圖（次數 + 轉移比例 %） ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 左圖：轉換次數熱力圖
im0 = axes[0].imshow(transition_counts.values, cmap="Blues", aspect="auto")
axes[0].set_xticks(np.arange(len(categories)))
axes[0].set_yticks(np.arange(len(categories)))
axes[0].set_xticklabels(categories, rotation=15)
axes[0].set_yticklabels(categories)
axes[0].set_xlabel("Next CPU State (t+1)")
axes[0].set_ylabel("Current CPU State (t)")
axes[0].set_title("CPU State Transition Counts (t -> t+1)")
cbar0 = fig.colorbar(im0, ax=axes[0])
cbar0.set_label("Transition Count")

thresh0 = transition_counts.values.max() / 2.0 if transition_counts.values.size else 0
for i in range(len(categories)):
    for j in range(len(categories)):
        val = int(transition_counts.values[i, j])
        text_color = "white" if val > thresh0 else "black"
        axes[0].text(j, i, f"{val:,}", ha="center", va="center", color=text_color, fontsize=10)

# 右圖：狀態轉移比例熱力圖（Row-normalized %）
im1 = axes[1].imshow(transition_probs.values, cmap="Oranges", vmin=0, vmax=100, aspect="auto")
axes[1].set_xticks(np.arange(len(categories)))
axes[1].set_yticks(np.arange(len(categories)))
axes[1].set_xticklabels(categories, rotation=15)
axes[1].set_yticklabels(categories)
axes[1].set_xlabel("Next CPU State (t+1)")
axes[1].set_ylabel("Current CPU State (t)")
axes[1].set_title("CPU State Transition Probability (%)")
cbar1 = fig.colorbar(im1, ax=axes[1])
cbar1.set_label("Transition Probability (%)")

for i in range(len(categories)):
    for j in range(len(categories)):
        pct = transition_probs.values[i, j]
        text_color = "white" if pct > 50 else "black"
        axes[1].text(j, i, f"{pct:.1f}%", ha="center", va="center", color=text_color, fontsize=10)

plt.tight_layout()
plt.savefig("state_transition_heatmap.png", dpi=150)
plt.close()
print("已儲存圖表：state_transition_heatmap.png")

print("\n全部 6 張圖表皆已成功輸出！")