"""Optional Plotly views of the fitted priors; no training recordings required."""
from __future__ import annotations
import numpy as np


def atlas_figure(model, *, labels=None, ellipsoids=False):
    import plotly.graph_objects as go
    p = model.priors["positions"]
    names = p["labels"].astype(str)
    rows = np.arange(len(names)) if labels is None else np.array([list(names).index(n) for n in labels])
    xyz = p["position_mean"]
    fig=go.Figure(go.Scatter3d(x=xyz[rows,0],y=xyz[rows,2],z=xyz[rows,1],
        mode="markers+text" if len(rows)<30 else "markers",text=names[rows],textposition="top center",
        customdata=p["position_count"][rows],
        marker=dict(size=4,color=xyz[rows,0],colorscale="Viridis",showscale=False),
        hovertemplate="%{text}<br>AP %{x:.2f} · LR %{y:.2f} · DV %{z:.2f} µm<br>support %{customdata}<extra></extra>"))
    if ellipsoids:
        u,v=np.meshgrid(np.linspace(0,2*np.pi,20),np.linspace(0,np.pi,12))
        sphere=np.stack([np.cos(u)*np.sin(v),np.sin(u)*np.sin(v),np.cos(v)],axis=-1)
        # Unit-Mahalanobis contours of predictive covariance, not confidence
        # ellipsoids of the estimated centroid or identity probabilities.
        for row in rows:
            eig,vec=np.linalg.eigh(p["position_cov_predictive"][row])
            cloud=(sphere*np.sqrt(np.maximum(eig,0)))@vec.T+xyz[row]
            fig.add_surface(x=cloud[...,0],y=cloud[...,2],z=cloud[...,1],opacity=.12,
                showscale=False,colorscale=[[0,"#527ab8"],[1,"#527ab8"]],hoverinfo="skip")
    fig.update_layout(template="plotly_white",height=620,showlegend=False,
        title="Fitted head-neuron atlas · predictive variation across animals",
        margin=dict(l=0,r=0,b=0,t=45),
        scene=dict(xaxis_title="AP (µm)",yaxis_title="LR (µm)",zaxis_title="DV (µm)",
            aspectmode="data",camera=dict(eye=dict(x=0,y=-2.4,z=.35),up=dict(x=0,y=0,z=1),
                                         projection=dict(type="orthographic"))))
    return fig


def prior_heatmap(model, kind="distance"):
    import plotly.graph_objects as go
    a=model.priors["prior"].arrays
    names=a["labels"].astype(str)
    if kind=="distance":
        z=a["distance_mean"];title="Mean pairwise distance (µm)";scale="Viridis"
    elif kind=="AP_order":
        z=a["order_probability"][...,0];title="P(target is anterior to source)";scale="RdBu"
    elif kind=="activity":
        saved=model.priors["pairs"]
        metric=list(saved["metrics"].astype(str)).index("spearman")
        z=saved["mean"][metric];title="Across-animal prior of within-animal Spearman coupling (Fisher z)";scale="RdBu"
    else:
        raise ValueError("kind must be distance, AP_order or activity.")
    fig=go.Figure(go.Heatmap(z=z,x=names,y=names,colorscale=scale,
        hovertemplate="%{y} → %{x}<br>%{z:.4g}<extra></extra>"))
    fig.update_layout(template="plotly_white",title=title,height=650,
                      xaxis_title="Target identity",yaxis_title="Source identity")
    return fig
