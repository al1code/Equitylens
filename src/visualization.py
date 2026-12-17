"""Grafikler için ortak biçim. İnternet gerektirmeyen alternatif çizim."""
import streamlit as st
import pandas as pd
from src.features import PCT

try:
    import plotly.express as px
except ImportError:
    px = None

GREEN = "#44d7b0"
BLUE = "#79aaff"


def value(name, number):
    if pd.isna(number):
        return "—"
    if name in PCT:
        return f"%{100*number:.2f}"
    return f"{number:,.2f}"


def chart(data, x, y, kind="bar", color=GREEN, height=285):
    frame = data[[x,y]].copy()
    if kind != "line":
        frame = frame.dropna()
    if frame[y].notna().sum() == 0:
        st.info("Bu gösterge için gözlem yok.")
        return
    if px is not None:
        fig = (px.line(frame,x=x,y=y,markers=True) if kind=="line" else px.bar(frame,x=x,y=y))
        fig.update_layout(height=height,margin=dict(l=0,r=10,t=10,b=0),colorway=[color],
                          paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#aec1d7",showlegend=False)
        if kind=="bar":
            fig.update_traces(marker_color=color)
        else:
            fig.update_traces(line_color=color,connectgaps=False)
        fig.update_xaxes(type="category",title=None)
        fig.update_yaxes(gridcolor="#253246",title=None)
        st.plotly_chart(fig,theme=None,width="stretch")
    else:
        import altair as alt
        base=alt.Chart(frame).encode(x=alt.X(x+":N",sort=None,title=None,axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y(y+":Q",title=None),tooltip=[x,y])
        if kind=="line":
            frame["segment"] = frame[y].isna().cumsum()
            plot = base.mark_line(color=color,point=True).encode(detail="segment:N")
        else:
            plot = base.mark_bar(color=color,cornerRadiusTopLeft=4,cornerRadiusTopRight=4)
        st.altair_chart(plot.properties(height=height-45),width="stretch")
