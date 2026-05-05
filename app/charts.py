import altair as alt
import pandas as pd

PALETTE = {
    "teal": "#0F766E",
    "blue": "#1D4ED8",
    "orange": "#F97316",
    "gray": "#94A3B8",
    "green": "#16A34A",
}

AXIS_X = alt.Axis(labelAngle=0, labelLimit=220)
AXIS_X_VERTICAL = alt.Axis(labelAngle=-90, labelLimit=260, labelOverlap=False, labelFontSize=11)
AXIS_Y_HEATMAP = alt.Axis(labelLimit=260, labelFontSize=12)


def chart_pr(curve_df: pd.DataFrame, marker_df: pd.DataFrame):
    return (
        alt.Chart(curve_df)
        .mark_line(color=PALETTE["blue"], strokeWidth=3)
        .encode(x=alt.X("recall:Q", title="Recall"), y=alt.Y("precision:Q", title="Precision"))
        + alt.Chart(marker_df)
        .mark_point(color=PALETTE["orange"], fill=PALETTE["orange"], filled=True, size=120, strokeWidth=0)
        .encode(x="recall:Q", y="precision:Q")
    ).properties(height=260)


def chart_roc(curve_df: pd.DataFrame, marker_df: pd.DataFrame):
    return (
        alt.Chart(curve_df)
        .mark_line(color=PALETTE["teal"], strokeWidth=3)
        .encode(x=alt.X("fpr:Q", title="False Positive Rate"), y=alt.Y("tpr:Q", title="True Positive Rate"))
        + alt.Chart(marker_df)
        .mark_point(color=PALETTE["orange"], fill=PALETTE["orange"], filled=True, size=120, strokeWidth=0)
        .encode(x="fpr:Q", y="tpr:Q")
    ).properties(height=260)


def chart_f1(thr_df: pd.DataFrame, marker_df: pd.DataFrame):
    return (
        alt.Chart(thr_df)
        .mark_line(color=PALETTE["green"], strokeWidth=3)
        .encode(x=alt.X("threshold:Q", title="Threshold"), y=alt.Y("f1:Q", title="F1"))
        + alt.Chart(marker_df)
        .mark_point(color=PALETTE["orange"], fill=PALETTE["orange"], filled=True, size=120, strokeWidth=0)
        .encode(x="threshold:Q", y="f1:Q")
    ).properties(height=240)


def pearson_heatmap(df: pd.DataFrame, columns: list[str]):
    corr_df = df[columns].corr(method="pearson")
    corr = corr_df.reset_index().melt("index")
    corr.columns = ["feature_y", "feature_x", "corr"]
    corr["corr_label"] = corr["corr"].map(lambda value: f"{value:.2f}")

    chart_width = max(620, len(columns) * 72)
    chart_height = max(420, len(columns) * 46)

    base = alt.Chart(corr).encode(
        x=alt.X("feature_x:N", axis=AXIS_X_VERTICAL, title=None, sort=columns),
        y=alt.Y("feature_y:N", axis=AXIS_Y_HEATMAP, title=None, sort=columns),
    )

    heatmap = base.mark_rect().encode(
        color=alt.Color(
            "corr:Q",
            scale=alt.Scale(scheme="redblue", domain=[-0.35, 0.35], clamp=True),
            title="corr",
        ),
        tooltip=["feature_x:N", "feature_y:N", alt.Tooltip("corr:Q", format=".3f")],
    )

    labels = base.mark_text(fontSize=11).encode(
        text="corr_label:N",
        color=alt.condition("abs(datum.corr) > 0.45", alt.value("white"), alt.value("#0f172a")),
    )

    return (heatmap + labels).properties(width=chart_width, height=chart_height), corr_df


def story_chart_numeric(agg: pd.DataFrame, feature: str):
    return (
        alt.Chart(agg)
        .mark_line(color=PALETTE["blue"], strokeWidth=3, point=True)
        .encode(
            x=alt.X("bucket:N", sort=None, axis=AXIS_X, title=f"Buckets of {feature}"),
            y=alt.Y("rate:Q", scale=alt.Scale(domain=[0, 1]), title="Delinquency rate"),
            tooltip=["bucket:N", alt.Tooltip("rate:Q", format=".2%"), "volume:Q"],
        )
        .properties(height=230)
    )


def story_chart_categorical(agg: pd.DataFrame, feature: str):
    return (
        alt.Chart(agg)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("rate:Q", scale=alt.Scale(domain=[0, 1]), title="Delinquency rate"),
            y=alt.Y(f"{feature}:N", sort="-x", axis=AXIS_X, title=feature),
            color=alt.Color("volume:Q", scale=alt.Scale(scheme="blues"), title="Volume"),
            tooltip=[f"{feature}:N", alt.Tooltip("rate:Q", format=".2%"), "volume:Q"],
        )
        .properties(height=260)
    )


def labeled_boxplot_chart(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    group_title: str | None = None,
    value_title: str | None = None,
    sort: list[str] | None = None,
    height: int = 260,
    group_axis: alt.Axis = AXIS_X,
):
    if df.empty:
        return alt.Chart(pd.DataFrame())

    stats = (
        df.groupby(group_col, observed=False)[value_col]
        .agg(
            min="min",
            q1=lambda s: s.quantile(0.25),
            median="median",
            q3=lambda s: s.quantile(0.75),
            max="max",
        )
        .reset_index()
    )

    base = alt.Chart(stats).encode(
        x=alt.X(f"{group_col}:N", title=group_title, sort=sort, axis=group_axis),
    )

    whisker = base.mark_rule(color=PALETTE["gray"], strokeWidth=2).encode(
        y=alt.Y("min:Q", title=value_title or value_col),
        y2="max:Q",
    )

    box = base.mark_bar(size=42, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        y="q1:Q",
        y2="q3:Q",
        color=alt.Color(f"{group_col}:N", legend=None, scale=alt.Scale(range=[PALETTE["blue"], PALETTE["orange"], PALETTE["teal"], PALETTE["green"], PALETTE["gray"]])),
    )

    median = base.mark_tick(color="white", thickness=3, size=42).encode(y="median:Q")

    label_specs = [
        ("min", -34, 12),
        ("q1", -34, -2),
        ("median", 34, -2),
        ("q3", 34, -2),
        ("max", 34, -12),
    ]

    label_layers = []
    for stat_name, dx, dy in label_specs:
        label_layers.append(
            base.mark_text(fontSize=10, dx=dx, dy=dy, color="#E2E8F0")
            .encode(
                y=f"{stat_name}:Q",
                text=alt.Text(f"{stat_name}:Q", format=",.2f"),
            )
        )

    chart = whisker + box + median
    for layer in label_layers:
        chart += layer

    return chart.properties(height=height)
