# rail_sim_streamlit.py
# הפעלה: streamlit run rail_sim_streamlit.py

import streamlit as st
import simpy, random, math
import pandas as pd
import plotly.express as px
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

st.set_page_config(page_title="הדמיית רכבות – מסילה חד-מסילתית", layout="wide")

# =======================
# Data structures
# =======================

@dataclass
class Block:
    idx: int
    length_km: float
    vmax_kmh: float
    occupied: bool = False
    last_exit_time: float = -1e9  # for headway enforcement
    name: str = ""

@dataclass
class TrainMetrics:
    name: str
    distance_km: float = 0.0
    move_time_s: float = 0.0
    dwell_time_s: float = 0.0
    wait_time_s: float = 0.0
    total_time_s: float = 0.0
    blocks_crossed: int = 0

@dataclass
class TrainPlan:
    name: str
    start_block: int
    direction: int  # +1 forward, -1 backward
    start_time_s: float = 0.0

class RailSim:
    def __init__(self, env, blocks: List[Block], headway_s=90, dwell_s=45, speed_noise=0.1, safety_buffer_s=5):
        self.env = env
        self.blocks = blocks
        self.headway_s = headway_s
        self.dwell_s = dwell_s
        self.speed_noise = speed_noise
        self.safety_buffer_s = safety_buffer_s
        self.log: List[Tuple[float, str, int, str]] = []  # (time, train, block_idx, event)
        self.metrics: Dict[str, TrainMetrics] = {}

    def run_train(self, plan: TrainPlan):
        name = plan.name
        blk = plan.start_block
        dir_ = plan.direction
        if name not in self.metrics:
            self.metrics[name] = TrainMetrics(name=name)

        # respect start time
        if plan.start_time_s > self.env.now:
            yield self.env.timeout(plan.start_time_s - self.env.now)

        while 0 <= blk < len(self.blocks):
            b = self.blocks[blk]

            # wait until block is free and headway satisfied
            wait_start = self.env.now
            while b.occupied or (self.env.now - b.last_exit_time < self.headway_s):
                yield self.env.timeout(1)
            self.metrics[name].wait_time_s += (self.env.now - wait_start)

            # enter block
            b.occupied = True
            self.log.append((self.env.now, name, blk, "enter"))

            # speed with noise
            v = b.vmax_kmh * random.uniform(1 - self.speed_noise, 1 + self.speed_noise)
            v = max(v, 1.0)  # avoid zero
            t_block = (b.length_km / v) * 3600.0 + self.safety_buffer_s
            move_start = self.env.now
            yield self.env.timeout(t_block)
            self.metrics[name].move_time_s += (self.env.now - move_start)
            self.metrics[name].distance_km += b.length_km
            self.metrics[name].blocks_crossed += 1

            # exit block
            b.occupied = False
            b.last_exit_time = self.env.now
            self.log.append((self.env.now, name, blk, "exit"))

            # dwell at end of block (simplified: station at every block end)
            dwell = self.dwell_s * random.uniform(0.8, 1.2) if self.dwell_s > 0 else 0
            if dwell > 0:
                dwell_start = self.env.now
                yield self.env.timeout(dwell)
                self.metrics[name].dwell_time_s += (self.env.now - dwell_start)

            # next block
            blk += dir_

        # finished
        self.metrics[name].total_time_s = self.metrics[name].move_time_s + self.metrics[name].dwell_time_s + self.metrics[name].wait_time_s

def build_blocks(n_blocks: int, length_km: float, vmax_kmh: float) -> List[Block]:
    return [Block(i, length_km, vmax_kmh, False, -1e9, name=f"בלוק {i}") for i in range(n_blocks)]

def run_sim(n_blocks=8, length_km=1.0, vmax_kmh=80.0, headway_s=90, dwell_s=45, n_forward=2, n_backward=1,
            speed_noise=0.1, sim_minutes=30, seed=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    random.seed(seed)
    env = simpy.Environment()
    blocks = build_blocks(n_blocks, length_km, vmax_kmh)
    sim = RailSim(env, blocks, headway_s=headway_s, dwell_s=dwell_s, speed_noise=speed_noise)

    plans: List[TrainPlan] = []
    # forward trains start at block 0
    for i in range(n_forward):
        plans.append(TrainPlan(name=f"F{i+1}", start_block=0, direction=+1, start_time_s=i*headway_s))
    # backward trains start at last block
    for j in range(n_backward):
        plans.append(TrainPlan(name=f"B{j+1}", start_block=n_blocks-1, direction=-1, start_time_s=j*headway_s))

    for p in plans:
        env.process(sim.run_train(p))

    env.run(until=sim_minutes * 60)

    log_df = pd.DataFrame(sim.log, columns=["time_s", "train", "block", "event"])
    # Build a time-space dataset for plotting paths
    # We approximate each block traversal as linear from enter to exit time
    segments = []
    for tr in log_df["train"].unique():
        tdf = log_df[log_df["train"] == tr].sort_values(["time_s", "event"])
        # pair enter/exit per block
        open_enter = None
        enter_time = None
        for _, row in tdf.iterrows():
            if row["event"] == "enter":
                open_enter = row["block"]
                enter_time = row["time_s"]
            elif row["event"] == "exit" and open_enter is not None:
                exit_time = row["time_s"]
                b = int(open_enter)
                segments.append({"train": tr, "block": b, "t0": enter_time, "t1": exit_time})
                open_enter = None
    seg_df = pd.DataFrame(segments)

    # metrics
    mrows = []
    for name, m in sim.metrics.items():
        mrows.append({
            "train": name,
            "distance_km": round(m.distance_km, 3),
            "move_time_min": round(m.move_time_s/60.0, 2),
            "dwell_time_min": round(m.dwell_time_s/60.0, 2),
            "wait_time_min": round(m.wait_time_s/60.0, 2),
            "total_time_min": round(m.total_time_s/60.0, 2),
            "blocks_crossed": m.blocks_crossed
        })
    metrics_df = pd.DataFrame(mrows).sort_values("train")

    return seg_df, metrics_df

# =======================
# UI
# =======================

st.title("הדמיית רכבות – מסילה חד-מסילתית (SimPy + Streamlit)")
st.markdown("שנו פרמטרים בצד שמאל ולחצו **Run** להרצה.")

with st.sidebar:
    st.header("פרמטרים")
    n_blocks = st.number_input("מספר בלוקים (N)", 3, 50, 8, 1)
    length_km = st.number_input("אורך בלוק (ק\"מ)", 0.1, 10.0, 1.0, 0.1)
    vmax_kmh  = st.number_input("מהירות מרבית (קמ\"ש)", 10.0, 200.0, 80.0, 5.0)
    headway_s = st.number_input("Headway (שניות)", 0, 600, 90, 5)
    dwell_s   = st.number_input("Dwell בתחנות (שניות)", 0, 300, 45, 5)
    n_forward = st.number_input("רכבות קדימה (→)", 0, 10, 2, 1)
    n_backward= st.number_input("רכבות אחורה (←)", 0, 10, 1, 1)
    speed_noise = st.slider("סטיית מהירות אקראית ±", 0.0, 0.5, 0.1, 0.01)
    sim_minutes = st.number_input("משך סימולציה (דקות)", 1, 240, 30, 1)
    seed = st.number_input("Seed", 0, 999999, 42, 1)

    run = st.button("Run", type="primary")

if run:
    with st.spinner("מריץ סימולציה..."):
        seg_df, metrics_df = run_sim(
            n_blocks=int(n_blocks),
            length_km=float(length_km),
            vmax_kmh=float(vmax_kmh),
            headway_s=int(headway_s),
            dwell_s=int(dwell_s),
            n_forward=int(n_forward),
            n_backward=int(n_backward),
            speed_noise=float(speed_noise),
            sim_minutes=int(sim_minutes),
            seed=int(seed)
        )

    st.subheader("מדדים (KPIs)")
    st.dataframe(metrics_df, use_container_width=True)

    if not seg_df.empty:
        # Build time-space plot
        plot_df = []
        for _, row in seg_df.iterrows():
            plot_df.append({"train": row["train"], "time_min": row["t0"]/60.0, "block": row["block"]})
            plot_df.append({"train": row["train"], "time_min": row["t1"]/60.0, "block": row["block"]+1e-6})  # tiny offset
        plot_df = pd.DataFrame(plot_df)

        fig = px.line(plot_df, x="time_min", y="block", color="train", markers=True)
        fig.update_layout(title="דיאגרמת זמן–מרחב", xaxis_title="זמן (דקות)", yaxis_title="מספר בלוק")
        st.plotly_chart(fig, use_container_width=True)

        # Throughput per block - count exits
        st.subheader("תפוקה לפי בלוק (מספר יציאות)")
        # approximate throughput as number of exits per block
        # reconstruct exits from seg_df
        tp = seg_df.groupby("block")["train"].count().reset_index().rename(columns={"train":"count"})
        fig2 = px.bar(tp, x="block", y="count")
        fig2.update_layout(xaxis_title="בלוק", yaxis_title="מס' חציות", title="תפוקה לפי בלוק")
        st.plotly_chart(fig2, use_container_width=True)

        st.download_button(
            "הורדה: CSV של הסגמנטים",
            data=seg_df.to_csv(index=False).encode("utf-8"),
            file_name="segments.csv",
            mime="text/csv"
        )
        st.download_button(
            "הורדה: CSV של המדדים",
            data=metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="metrics.csv",
            mime="text/csv"
        )
else:
    st.info("בחרו פרמטרים ולחצו **Run** כדי להריץ את ההדמיה.")

st.caption("© 2025 – הדגמת סימולציה בסיסית למסילה חד-מסילתית. לצורכי לימוד.")
