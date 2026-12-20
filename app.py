# -*- coding: utf-8 -*-
"""智慧大棚 · 物联网环境监测平台

一个开箱即用的 Streamlit 演示应用：多设备环境数据看板、趋势曲线、告警中心。
数据由内置模型实时生成（含日周期与传感器漂移），不依赖任何外部接口与密钥。
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="智慧大棚 · 物联网监测平台",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEVICES: dict[str, str] = {
    "GH-01": "一号棚 · 育苗区",
    "GH-02": "二号棚 · 定植区",
    "GH-03": "三号棚 · 采摘区",
    "GH-04": "四号棚 · 试验区",
}

METRICS: dict[str, tuple[str, str]] = {
    "temperature": ("空气温度", "°C"),
    "humidity": ("空气湿度", "%"),
    "co2": ("CO₂ 浓度", "ppm"),
    "soil": ("土壤湿度", "%"),
    "light": ("光照强度", "klx"),
}

WINDOWS: dict[str, int] = {
    "最近 6 小时": 6,
    "最近 24 小时": 24,
    "最近 3 天": 72,
    "最近 7 天": 168,
}

RULES = [
    # (指标, 判断, 阈值, 等级, 说明)
    ("temperature", "high", 31.0, "严重", "棚内温度过高，建议立即开启通风与遮阳"),
    ("temperature", "low", 15.0, "提示", "夜间温度偏低，注意保温"),
    ("humidity", "high", 85.0, "警告", "空气湿度过高，易诱发霉病"),
    ("co2", "low", 420.0, "提示", "CO₂ 浓度偏低，可适当补气"),
    ("soil", "low", 35.0, "警告", "土壤缺水，请安排灌溉"),
]


@st.cache_data(show_spinner=False)
def build_dataset(days: int = 7, freq_min: int = 10, seed: int = 20261220) -> pd.DataFrame:
    """生成带自然波动的多设备环境数据。"""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now().floor("min")
    ts = pd.date_range(end - pd.Timedelta(days=days), end, freq=f"{freq_min}min")
    n = len(ts)
    hour = (ts.hour + ts.minute / 60.0).to_numpy()
    diurnal = np.sin((hour - 9.0) / 24.0 * 2 * np.pi)  # 白天高、夜间低

    frames = []
    for i, (dev, name) in enumerate(DEVICES.items()):
        eps = rng.normal(0.0, 1.0, n)
        drift = np.zeros(n)
        for k in range(1, n):
            drift[k] = 0.93 * drift[k - 1] + eps[k]

        temp = 23.0 + 0.9 * i + 4.6 * diurnal + 1.5 * drift + rng.normal(0, 0.14, n)
        hum = 67.0 - 1.2 * i - 5.5 * diurnal + 2.0 * drift * 0.8 + rng.normal(0, 0.35, n)
        co2 = 560.0 - 70.0 * diurnal + 45.0 * drift + rng.normal(0, 6, n)
        soil = 56.0 - 1.5 * i + 0.35 * drift - 0.05 * (np.arange(n) / n) * 18 + rng.normal(0, 0.25, n)
        sun = np.clip(np.sin((hour - 6.5) / 12.5 * np.pi), 0, None)
        light = 62.0 * sun * (0.75 + 0.05 * i) + 0.8 * np.clip(rng.normal(0, 2.2, n), 0, None)

        # 偶发采样尖峰，让曲线更接近真实传感器
        spike_idx = rng.choice(n, size=max(2, n // 220), replace=False)
        temp[spike_idx] += rng.choice([-1.0, 1.1], size=len(spike_idx))
        hum[spike_idx] -= 1.4

        df = pd.DataFrame(
            {
                "timestamp": ts,
                "device": dev,
                "device_name": name,
                "temperature": np.clip(temp, 10, 39),
                "humidity": np.clip(hum, 28, 96),
                "co2": np.clip(co2, 380, 1250),
                "soil": np.clip(soil, 24, 88),
                "light": np.clip(light, 0, 95),
            }
        )
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    for col in METRICS:
        data[col] = data[col].round(1)
    return data


def detect_alarms(data: pd.DataFrame) -> pd.DataFrame:
    """按阈值规则从时序数据中提取告警事件。"""
    events: list[dict] = []
    for dev, group in data.groupby("device", sort=True):
        group = group.sort_values("timestamp")
        for metric, direction, threshold, level, advice in RULES:
            hit = group[metric] > threshold if direction == "high" else group[metric] < threshold
            subset = group.loc[hit]
            if subset.empty:
                continue
            # 连续命中只保留首条，避免同一事件刷屏
            gap = subset["timestamp"].diff() > pd.Timedelta("40min")
            for _, row in subset.loc[gap.fillna(True)].iterrows():
                events.append(
                    {
                        "时间": row["timestamp"],
                        "设备": row["device"],
                        "区域": row["device_name"],
                        "指标": METRICS[metric][0],
                        "实测值": row[metric],
                        "阈值": threshold,
                        "等级": level,
                        "处置建议": advice,
                    }
                )
    if not events:
        return pd.DataFrame(
            columns=["时间", "设备", "区域", "指标", "实测值", "阈值", "等级", "处置建议"]
        )
    return pd.DataFrame(events).sort_values("时间", ascending=False).reset_index(drop=True)


def line_chart(df: pd.DataFrame, metric: str, smooth: bool) -> alt.Chart:
    label, unit = METRICS[metric]
    base = alt.Chart(df).encode(
        x=alt.X("timestamp:T", title=None, axis=alt.Axis(grid=False, format="%m-%d %H:%M")),
        y=alt.Y(f"{metric}:Q", title=f"{label}（{unit}）", scale=alt.Scale(zero=False)),
        color=alt.Color("device_name:N", title=None, legend=alt.Legend(orient="top", columns=4)),
        tooltip=[
            alt.Tooltip("timestamp:T", title="时间", format="%m-%d %H:%M"),
            alt.Tooltip("device_name:N", title="区域"),
            alt.Tooltip(f"{metric}:Q", title=label, format=".1f"),
        ],
    )
    line = (
        base.mark_line(interpolate="monotone", strokeWidth=2.2)
        if smooth
        else base.mark_line(strokeWidth=1.6)
    )
    return (
        line.properties(height=360, background="transparent")
        .configure_view(strokeOpacity=0)
        .interactive(bind_y=False)
    )


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(f"{x}:N", title=None, sort="-y", axis=alt.Axis(labelAngle=-20)),
            y=alt.Y(f"{y}:Q", title=title),
            color=alt.Color(f"{x}:N", legend=None, scale=alt.Scale(scheme="tealblues")),
            tooltip=[alt.Tooltip(f"{x}:N", title="类别"), alt.Tooltip(f"{y}:Q", title=title)],
        )
        .properties(height=300, background="transparent")
        .configure_view(strokeOpacity=0)
    )


def fmt_delta(current: float, previous: float, unit: str) -> str:
    diff = current - previous
    arrow = "▲" if diff >= 0 else "▼"
    return f"{arrow} {abs(diff):.1f}{unit}"


def main() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {
            background: linear-gradient(160deg, rgba(34,197,94,0.10), rgba(14,165,233,0.06));
            border: 1px solid rgba(148,163,184,0.25);
            border-radius: 14px;
            padding: 14px 16px;
        }
        [data-testid="stMetricValue"] {font-size: 1.75rem;}
        #MainMenu, footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    data = build_dataset()

    with st.sidebar:
        st.markdown("### 🌱 监测控制台")
        picked = st.multiselect(
            "选择监测区域",
            options=list(DEVICES.values()),
            default=list(DEVICES.values()),
        )
        window = st.radio("时间范围", list(WINDOWS), index=1)
        metric = st.selectbox(
            "主指标",
            options=list(METRICS),
            format_func=lambda k: f"{METRICS[k][0]}（{METRICS[k][1]}）",
        )
        smooth = st.toggle("平滑曲线", value=True)
        st.divider()
        st.caption("数据由内置模型生成，每 10 分钟一个采样点，含日周期与传感器漂移。")
        if st.button("🔄 重新采样", width="stretch"):
            build_dataset.clear()
            st.rerun()

    if not picked:
        st.warning("请至少选择一个监测区域。")
        return

    view = data[data["device_name"].isin(picked)].copy()
    cutoff = view["timestamp"].max() - pd.Timedelta(hours=WINDOWS[window])
    view = view[view["timestamp"] >= cutoff]
    latest = view.sort_values("timestamp").groupby("device_name").tail(1)
    before = view[view["timestamp"] <= cutoff + pd.Timedelta(hours=1)]
    prev_mean = before.groupby("device_name")[list(METRICS)].mean()

    st.title("智慧大棚 · 物联网环境监测平台")
    st.caption(
        f"在线区域 {len(picked)} 个 ｜ 采样点 {len(view):,} 条 ｜ "
        f"区间 {view['timestamp'].min():%Y-%m-%d %H:%M} ~ {view['timestamp'].max():%Y-%m-%d %H:%M}"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cur = latest["temperature"].mean()
        ref = prev_mean["temperature"].mean()
        st.metric("平均温度", f"{cur:.1f} °C", fmt_delta(cur, ref, "°C"))
    with c2:
        cur = latest["humidity"].mean()
        ref = prev_mean["humidity"].mean()
        st.metric("平均湿度", f"{cur:.1f} %", fmt_delta(cur, ref, "%"))
    with c3:
        cur = latest["co2"].mean()
        ref = prev_mean["co2"].mean()
        st.metric("CO₂ 浓度", f"{cur:.0f} ppm", fmt_delta(cur, ref, " ppm"))
    with c4:
        alarms = detect_alarms(view)
        critical = int((alarms["等级"] == "严重").sum()) if not alarms.empty else 0
        st.metric("告警事件", f"{len(alarms)} 条", f"其中严重 {critical} 条", delta_color="inverse")

    tab1, tab2, tab3 = st.tabs(["📈 实时趋势", "🚨 告警中心", "🧭 区域对比"])

    with tab1:
        label, unit = METRICS[metric]
        st.subheader(f"{label}走势")
        st.altair_chart(line_chart(view, metric, smooth), width="stretch")

        # 光照只在白天有意义，单独用面积图呈现累计强度
        light_daily = (
            view.assign(日期=view["timestamp"].dt.strftime("%m-%d"))
            .groupby("日期", as_index=False)["light"]
            .mean()
        )
        st.subheader("日均光照强度")
        st.altair_chart(
            alt.Chart(light_daily)
            .mark_area(
                line={"color": "#eab308"},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(234,179,8,0.05)", offset=0),
                        alt.GradientStop(color="rgba(234,179,8,0.55)", offset=1),
                    ],
                    x1=0, x2=0, y1=1, y2=0,
                ),
            )
            .encode(
                x=alt.X("日期:N", title=None),
                y=alt.Y("light:Q", title="平均光照（klx）"),
                tooltip=[alt.Tooltip("日期:N", title="日期"), alt.Tooltip("light:Q", title="klx", format=".1f")],
            )
            .properties(height=240, background="transparent")
            .configure_view(strokeOpacity=0),
            width="stretch",
        )

    with tab2:
        st.subheader("告警事件列表")
        if alarms.empty:
            st.success("当前区间内没有触发任何阈值规则，环境稳定。")
        else:
            left, right = st.columns([1.5, 1])
            with left:
                level_filter = st.multiselect(
                    "按等级筛选", ["严重", "警告", "提示"], default=["严重", "警告", "提示"]
                )
            shown = alarms[alarms["等级"].isin(level_filter)]
            st.dataframe(
                shown,
                width="stretch",
                hide_index=True,
                height=380,
                column_config={
                    "时间": st.column_config.DatetimeColumn("时间", format="MM-DD HH:mm"),
                    "实测值": st.column_config.NumberColumn("实测值", format="%.1f"),
                    "阈值": st.column_config.NumberColumn("阈值", format="%.1f"),
                    "处置建议": st.column_config.TextColumn("处置建议", width="large"),
                },
            )
            with right:
                st.markdown("**告警类型分布**")
                by_metric = (
                    alarms.groupby("指标", as_index=False).size().rename(columns={"size": "告警数"})
                )
                st.altair_chart(bar_chart(by_metric, "指标", "告警数", "条"), width="stretch")
                st.markdown("**告警等级分布**")
                by_level = (
                    alarms.groupby("等级", as_index=False).size().rename(columns={"size": "告警数"})
                )
                st.altair_chart(bar_chart(by_level, "等级", "告警数", "条"), width="stretch")

    with tab3:
        st.subheader("区域最新读数")
        cols = st.columns(len(picked))
        for col, name in zip(cols, picked):
            row = latest[latest["device_name"] == name].iloc[0]
            with col:
                st.markdown(f"**{name}**")
                st.metric("温度", f"{row['temperature']:.1f} °C")
                st.metric("湿度", f"{row['humidity']:.1f} %")
                st.metric("土壤", f"{row['soil']:.1f} %")

        st.subheader("各区域指标均值")
        summary = (
            view.groupby("device_name", as_index=False)[list(METRICS)]
            .mean()
            .rename(columns={k: v[0] for k, v in METRICS.items()})
        )
        st.dataframe(
            summary.round(1),
            width="stretch",
            hide_index=True,
            column_config={"device_name": st.column_config.TextColumn("区域")},
        )

    st.divider()
    dl1, dl2 = st.columns([1, 3])
    with dl1:
        st.download_button(
            "⬇️ 导出当前区间数据",
            data=view.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"iot_env_{window.replace(' ', '')}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.caption("导出为 CSV（UTF-8 BOM），可直接用 Excel 打开。")


main()

