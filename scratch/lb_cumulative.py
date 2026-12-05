#%% The public board's scored submissions over time, all teams, every row (a team's repeats included): figures/lb_cumulative.html.
#   python scratch/lb_cumulative.py
# Top: the running total. Bottom: rows per 6 hours. The board's API lists scored rows only, so failed and withdrawn runs are not counted. Times are CST.
import datetime as dt
import json
import urllib.request

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CST = dt.timezone(dt.timedelta(hours=-6))
BLUE, INK, MUTED, GRID, BG = "#3987e5", "#e6e6e6", "#9a9a9a", "#2c2c2c", "#141414"
rows = json.load(urllib.request.urlopen("https://ndif-looped-lens-challenge.hf.space/api/leaderboard"))["rows"]
times = sorted(dt.datetime.fromisoformat(r["submitted_at"]).astimezone(CST).replace(tzinfo=None) for r in rows if not r["baseline"])
teams = len({r["team"] for r in rows if not r["baseline"]})
now = dt.datetime.now(CST).replace(tzinfo=None)
start = times[0].replace(hour=times[0].hour // 6 * 6, minute=0, second=0, microsecond=0)
edges = [start + dt.timedelta(hours=6 * k) for k in range(int((now - start).total_seconds() // 21600) + 2)]
counts, _ = np.histogram([t.timestamp() for t in times], [e.timestamp() for e in edges])
EVENTS = [(dt.datetime(2026, 11, 27, 12, 7), "dataset D goes live;<br>one submission per 6 h", 1), (dt.datetime(2026, 12, 5, 5, 59), "phase 1 closes<br>Dec 05 05:59", 0.5)]  # (when, label, height of the label in the top panel)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4], subplot_titles=["Running total of scored submissions", "Scored submissions per 6 hours"])
fig.add_trace(go.Scatter(x=times + [now], y=list(range(1, len(times) + 1)) + [len(times)], mode="lines", line=dict(color=BLUE, width=2, shape="hv"), fill="tozeroy", fillcolor="rgba(57,135,229,0.12)",
                         hovertemplate="%{x|%b %d %H:%M} CST<br>%{y:,} submissions so far<extra></extra>"), 1, 1)
fig.add_trace(go.Bar(x=[e + dt.timedelta(hours=3) for e in edges[:-1]], y=counts, width=6 * 3600 * 1000 * 0.9, marker_color=BLUE, marker_line_width=0,
                     customdata=[[e.strftime("%b %d %H:%M"), (e + dt.timedelta(hours=6)).strftime("%H:%M")] for e in edges[:-1]], hovertemplate="%{customdata[0]} to %{customdata[1]} CST<br>%{y} submissions<extra></extra>"), 2, 1)
for when, label, y in EVENTS:
    fig.add_vline(x=when, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_annotation(x=when, y=y, yref="y domain", text=label, showarrow=False, xanchor="right", yanchor="top", xshift=-6, align="right", font=dict(size=11, color=MUTED))
fig.add_annotation(x=now, y=len(times), text=f"<b>{len(times):,}</b> from {teams} teams<br>{now:%b %d %H:%M} CST", showarrow=False, xanchor="right", yanchor="bottom", xshift=-8, yshift=4, align="right", font=dict(size=12, color=INK))
fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=INK, size=12), showlegend=False, height=720, margin=dict(l=60, r=30, t=90, b=50), bargap=0,
                  title=dict(text="Looped Lens Challenge: submissions on the public board over time<br><sup>Every scored row of every team, repeats included. Failed and withdrawn runs are not listed by the board. Times are CST.</sup>", x=0.01))
fig.update_xaxes(gridcolor=GRID, range=[start, dt.datetime(2026, 12, 5, 12)], dtick=86400000, tickformat="%b %d")
fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=",")
fig.write_html("figures/lb_cumulative.html", include_plotlyjs="cdn")
print(f"{len(times)} rows from {teams} teams, {times[0]:%m-%d %H:%M} to {times[-1]:%m-%d %H:%M} CST; the last eight 6-hour blocks (the last one unfinished): {counts[counts.nonzero()[0][-1] - 7:counts.nonzero()[0][-1] + 1].tolist()}")
