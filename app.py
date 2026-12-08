from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

from core import (
    ACTIVATIONS, H_2D_LIST, H_LIST, TWO_PI,
    contributions, load_model, make_1d_data, make_2d_data, predict,
    target_2d, to_tensors, train_model,
)

ARTIFACTS = Path(__file__).parent / "artifacts" / "experiments.pt"
COLORS = {"tanh": "#1f77b4", "sigmoid": "#2ca02c", "relu": "#d62728"}
X_PLOT = np.linspace(-TWO_PI, TWO_PI, 1000).reshape(-1, 1)
PI_TICKS = dict(
    tickvals=[-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi],
    ticktext=["-2π", "-π", "0", "π", "2π"],
)
TARGETS = {
    "sin(x)": np.sin,
    "sin(2x)": lambda x: np.sin(2 * x),
    "|sin(x)|": lambda x: np.abs(np.sin(x)),
}

st.set_page_config(page_title="Shallow NN Function Approximation", layout="wide")


@st.cache_resource
def load_results():
    if not ARTIFACTS.exists():
        return None
    return torch.load(ARTIFACTS, map_location="cpu", weights_only=True)


@st.cache_resource
def get_model(dim, key):
    return load_model(load_results()[dim]["models"][key])


@st.cache_data
def data_1d():
    return make_1d_data()


def style(fig, height=420, xlabel="x", ylabel="y", pi_axis=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis_title=xlabel,
        yaxis_title=ylabel,
    )
    if pi_axis:
        fig.update_xaxes(**PI_TICKS)
    return fig


def missing_artifacts():
    st.warning("Pre-trained results not found. Run `python train.py` and restart the app.")


results = load_results()
x_train, y_train, x_test, y_test = data_1d()

st.title("Function Approximation with a Shallow Neural Network")
st.caption("One hidden layer, synthetic data from y = sin(x) on [-2π, 2π], built with PyTorch.")

tabs = st.tabs([
    "Overview", "Experiments", "Approximation", "Neuron contributions",
    "Extrapolation", "2D bonus", "Playground",
])

with tabs[0]:
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("The model")
        st.latex(r"\hat{y}(x) = \sum_{j=1}^{H} v_j\,\phi(w_j x + b_j) + c")
        st.markdown(
            "Every hidden neuron produces one simple shape. With `tanh` or `sigmoid` "
            "that shape is an S-curve; with `ReLU` it is a hinge (a line that bends once). "
            "The output layer scales each shape by $v_j$, adds them up and shifts the "
            "result by $c$.\n\n"
            "- $w_j$ sets how steep neuron $j$ is\n"
            "- $b_j$ sets where along the x-axis it switches\n"
            "- $v_j$ sets its height and sign\n"
            "- $c$ moves the whole curve up or down\n\n"
            "Fitting sin(x) means finding a set of these pieces whose sum follows the wave."
        )
        st.subheader("Setup")
        st.markdown(
            "- 200 random training points, 500 unseen test points\n"
            "- Input scaled from [-2π, 2π] to [-1, 1] so tanh/sigmoid don't saturate\n"
            "- Adam, lr = 0.01, 4000 full-batch epochs, MSE loss\n"
            "- Each configuration trained with 3 seeds; the run with the lowest "
            "training loss is kept, so the test set is never used for selection"
        )
    with right:
        st.subheader("Data")
        fig = go.Figure()
        fig.add_scatter(x=X_PLOT[:, 0], y=np.sin(X_PLOT[:, 0]), name="sin(x)",
                        line=dict(color="black", width=2))
        fig.add_scatter(x=x_train[:, 0], y=y_train[:, 0], mode="markers", name="train (200)",
                        marker=dict(size=6, color="#1f77b4", opacity=0.7))
        fig.add_scatter(x=x_test[:60, 0], y=y_test[:60, 0], mode="markers", name="test (60 of 500)",
                        marker=dict(size=6, color="#ff7f0e", opacity=0.7))
        st.plotly_chart(style(fig, height=460), use_container_width=True)

with tabs[1]:
    if results is None:
        missing_artifacts()
    else:
        mse = results["1d"]["test_mse"]
        table = pd.DataFrame(
            {act: [mse[f"{act}/{h}"] for h in H_LIST] for act in ACTIVATIONS},
            index=pd.Index(H_LIST, name="H"),
        )

        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Test MSE vs number of hidden neurons")
            fig = go.Figure()
            for act in ACTIVATIONS:
                fig.add_scatter(x=list(H_LIST), y=table[act], mode="lines+markers", name=act,
                                line=dict(color=COLORS[act], width=2))
            fig.update_xaxes(type="log", tickvals=list(H_LIST), ticktext=[str(h) for h in H_LIST])
            fig.update_yaxes(type="log")
            st.plotly_chart(style(fig, xlabel="hidden neurons H", ylabel="test MSE (log)", pi_axis=False),
                            use_container_width=True)
        with right:
            st.subheader("Unseen test MSE")
            st.dataframe(
                table,
                use_container_width=True,
                column_config={a: st.column_config.NumberColumn(format="%.6f") for a in ACTIVATIONS},
            )

        st.subheader("Training loss")
        h = st.select_slider("Hidden neurons", options=H_LIST, value=16, key="loss_h")
        fig = go.Figure()
        for act in ACTIVATIONS:
            hist = results["1d"]["losses"][f"{act}/{h}"].numpy()
            fig.add_scatter(y=hist, name=act, line=dict(color=COLORS[act], width=1.6))
        fig.update_yaxes(type="log")
        st.plotly_chart(style(fig, xlabel="epoch", ylabel="training MSE (log)", pi_axis=False),
                        use_container_width=True)

        st.markdown(
            "With 1–2 neurons every activation underfits: one or two pieces cannot make "
            "two full periods. tanh and sigmoid drop to ~1e-4 or below from H = 6, while ReLU "
            "needs far more neurons because it has to build curvature out of straight segments. "
            "Past H = 16 the gains flatten out, and in the saved run sigmoid even gets slightly worse."
        )

with tabs[2]:
    if results is None:
        missing_artifacts()
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            h = st.select_slider("Hidden neurons", options=H_LIST, value=4, key="approx_h")
        with c2:
            acts = st.multiselect("Activations", ACTIVATIONS, default=list(ACTIVATIONS))

        cols = st.columns(max(len(acts), 1))
        for col, act in zip(cols, acts):
            col.metric(f"{act} test MSE", f"{results['1d']['test_mse'][f'{act}/{h}']:.6f}")

        fig = go.Figure()
        fig.add_scatter(x=X_PLOT[:, 0], y=np.sin(X_PLOT[:, 0]), name="sin(x)",
                        line=dict(color="black", width=3))
        for act in acts:
            y_hat = predict(get_model("1d", f"{act}/{h}"), X_PLOT)[:, 0]
            fig.add_scatter(x=X_PLOT[:, 0], y=y_hat, name=f"{act} prediction",
                            line=dict(color=COLORS[act], width=2, dash="dash"))
        fig.add_scatter(x=x_test[:60, 0], y=y_test[:60, 0], mode="markers", name="unseen test points",
                        marker=dict(size=5, color="gray", opacity=0.6))
        fig.update_yaxes(range=[-1.6, 1.6])
        st.plotly_chart(style(fig, height=480), use_container_width=True)

with tabs[3]:
    if results is None:
        missing_artifacts()
    else:
        c1, c2 = st.columns(2)
        act = c1.selectbox("Activation", ACTIVATIONS, key="contrib_act")
        h = c2.select_slider("Hidden neurons", options=H_LIST, value=6, key="contrib_h")

        model = get_model("1d", f"{act}/{h}")
        parts = contributions(model, X_PLOT)
        bias = model.output.bias.item()
        order = np.argsort(-np.abs(parts).max(axis=0))
        k = st.slider("Neurons included in the sum (largest first)", 1, h, h) if h > 1 else 1
        partial = parts[:, order[:k]].sum(axis=1) + bias

        left, right = st.columns(2)
        with left:
            st.markdown(f"**Each neuron:** $v_j\\,\\mathrm{{{act}}}(w_j x + b_j)$")
            fig = go.Figure()
            for rank, j in enumerate(order):
                fig.add_scatter(x=X_PLOT[:, 0], y=parts[:, j], name=f"neuron {j + 1}",
                                showlegend=h <= 8, opacity=1.0 if rank < k else 0.2,
                                line=dict(width=1.8))
            fig.add_hline(y=0, line=dict(color="gray", width=1, dash="dot"))
            st.plotly_chart(style(fig, ylabel="neuron output"), use_container_width=True)
        with right:
            st.markdown(f"**Sum of {k} neuron(s) + bias c = {bias:.3f}**")
            fig = go.Figure()
            fig.add_scatter(x=X_PLOT[:, 0], y=np.sin(X_PLOT[:, 0]), name="sin(x)",
                            line=dict(color="black", width=3))
            fig.add_scatter(x=X_PLOT[:, 0], y=partial, name="partial sum",
                            line=dict(color=COLORS[act], width=2, dash="dash"))
            fig.update_yaxes(range=[-2, 2])
            st.plotly_chart(style(fig), use_container_width=True)

        full = parts.sum(axis=1) + bias
        gap = np.abs(full - predict(model, X_PLOT)[:, 0]).max()
        st.caption(f"Check: max |sum of pieces + c − model(x)| = {gap:.2e}")
        st.markdown(
            "Drag the slider down to remove neurons one at a time. With tanh a handful of "
            "S-curves, each switching at a different x, are enough to trace the peaks and "
            "troughs. With ReLU every neuron only adds a kink, so a smooth wave needs many of them."
        )

with tabs[4]:
    if results is None:
        missing_artifacts()
    else:
        c1, c2 = st.columns(2)
        h = c1.select_slider("Hidden neurons", options=H_LIST, value=16, key="ext_h")
        span = c2.slider("Evaluate on [-kπ, kπ], k =", 2.5, 5.0, 3.0, 0.5)

        x_ext = np.linspace(-span * np.pi, span * np.pi, 1500).reshape(-1, 1)
        y_ext = np.sin(x_ext)[:, 0]
        inside = np.abs(x_ext[:, 0]) <= TWO_PI

        fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=ACTIVATIONS)
        rows = []
        for i, act in enumerate(ACTIVATIONS, start=1):
            y_hat = predict(get_model("1d", f"{act}/{h}"), x_ext)[:, 0]
            err = (y_ext - y_hat) ** 2
            rows.append({"activation": act, "MSE inside [-2π, 2π]": err[inside].mean(),
                         "MSE outside": err[~inside].mean()})
            fig.add_vrect(x0=-TWO_PI, x1=TWO_PI, fillcolor="green", opacity=0.08,
                          line_width=0, row=1, col=i)
            fig.add_scatter(x=x_ext[:, 0], y=y_ext, name="sin(x)", showlegend=i == 1,
                            line=dict(color="black", width=2), row=1, col=i)
            fig.add_scatter(x=x_ext[:, 0], y=y_hat, name="prediction", showlegend=i == 1,
                            line=dict(color=COLORS[act], width=2, dash="dash"), row=1, col=i)
        fig.update_yaxes(range=[-2.5, 2.5])
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=60, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            pd.DataFrame(rows).set_index("activation"),
            use_container_width=True,
            column_config={
                "MSE inside [-2π, 2π]": st.column_config.NumberColumn(format="%.6f"),
                "MSE outside": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        st.markdown(
            "The green band is the training range. Outside it tanh and sigmoid saturate and "
            "go flat, and ReLU continues in a straight line from its last hinge. The network "
            "has fitted the data it saw; it has not learned that sin(x) repeats every 2π. "
            "ReLU's outside error can come out lower than tanh's at k = 3. That is not better "
            "extrapolation: tanh and sigmoid settle at a level far from the wave, while ReLU's "
            "lines have not drifted far yet. Increase k and the ReLU error grows quickly."
        )

with tabs[5]:
    if results is None:
        missing_artifacts()
    else:
        st.markdown("Same network with two inputs (2 → H → 1, tanh), 2000 training points, "
                    "5000 epochs, target $f(x_1, x_2) = \\sin(x_1)\\cos(x_2)$.")
        mse2 = results["2d"]["test_mse"]
        c1, c2 = st.columns([1, 2])
        h = c1.select_slider("Hidden neurons", options=H_2D_LIST, value=16, key="h2d")
        c2.dataframe(
            pd.DataFrame({"H": H_2D_LIST, "test MSE": [mse2[str(v)] for v in H_2D_LIST]}).set_index("H").T,
            use_container_width=True,
        )

        g = np.linspace(-TWO_PI, TWO_PI, 80)
        g1, g2 = np.meshgrid(g, g)
        grid = np.column_stack([g1.ravel(), g2.ravel()])
        z_true = target_2d(grid).reshape(g1.shape)
        z_pred = predict(get_model("2d", str(h)), grid).reshape(g1.shape)
        z_err = np.abs(z_true - z_pred)

        fig = make_subplots(
            rows=1, cols=3, specs=[[{"type": "surface"}] * 3],
            subplot_titles=("target", f"learned (H={h})", "absolute error"),
        )
        fig.add_trace(go.Surface(x=g, y=g, z=z_true, colorscale="Viridis", showscale=False), 1, 1)
        fig.add_trace(go.Surface(x=g, y=g, z=z_pred, colorscale="Viridis", showscale=False), 1, 2)
        fig.add_trace(go.Surface(x=g, y=g, z=z_err, colorscale="Magma"), 1, 3)
        fig.update_scenes(xaxis_title="x1", yaxis_title="x2", zaxis_title="f")
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "The 2D surface needs ten times more data than the 1D curve. More neurons did not "
            "help in the saved run: at a fixed 5000 epochs and lr = 0.01, H = 64 and 128 end with a slightly "
            "higher test error than H = 16."
        )

with tabs[6]:
    st.markdown("Train a single model in the browser session and see the result right away.")
    c1, c2, c3, c4 = st.columns(4)
    target_name = c1.selectbox("Target", list(TARGETS))
    act = c2.selectbox("Activation", ACTIVATIONS, key="pg_act")
    h = c3.slider("Hidden neurons", 1, 128, 8)
    n_train = c4.slider("Training points", 20, 1000, 200, 20)
    c1, c2, c3, _ = st.columns(4)
    epochs = c1.slider("Epochs", 500, 6000, 3000, 500)
    lr = c2.select_slider("Learning rate", options=[0.001, 0.003, 0.01, 0.03, 0.1], value=0.01)
    seed = c3.number_input("Seed", 0, 9999, 0)

    if st.button("Train", type="primary"):
        fn = TARGETS[target_name]
        xs = make_1d_data(n_train=n_train, seed=int(seed), fn=fn)
        bar = st.progress(0.0, text="training...")

        def report(epoch, total, loss):
            bar.progress(epoch / total, text=f"epoch {epoch}/{total} · loss {loss:.6f}")

        model, mse, hist = train_model(1, h, act, *to_tensors(*xs), epochs=epochs, lr=lr,
                                       seed=int(seed), on_progress=report)
        bar.empty()
        st.session_state.playground = dict(model=model, mse=mse, hist=hist, data=xs,
                                           target=target_name, act=act, h=h)

    run = st.session_state.get("playground")
    if run is not None:
        model, fn = run["model"], TARGETS[run["target"]]
        x_tr, y_tr, _, _ = run["data"]
        st.metric(f"{run['target']} · {run['act']} · H={run['h']} — unseen test MSE",
                  f"{run['mse']:.6f}")

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_scatter(x=X_PLOT[:, 0], y=fn(X_PLOT[:, 0]), name="target",
                            line=dict(color="black", width=3))
            fig.add_scatter(x=X_PLOT[:, 0], y=predict(model, X_PLOT)[:, 0], name="prediction",
                            line=dict(color=COLORS[run["act"]], width=2, dash="dash"))
            fig.add_scatter(x=x_tr[:, 0], y=y_tr[:, 0], mode="markers", name="train",
                            marker=dict(size=4, color="gray", opacity=0.5))
            st.plotly_chart(style(fig), use_container_width=True)
        with right:
            parts = contributions(model, X_PLOT)
            fig = go.Figure()
            for j in range(parts.shape[1]):
                fig.add_scatter(x=X_PLOT[:, 0], y=parts[:, j], name=f"neuron {j + 1}",
                                showlegend=parts.shape[1] <= 8, line=dict(width=1.5))
            st.plotly_chart(style(fig, ylabel="neuron output"), use_container_width=True)

        fig = go.Figure(go.Scatter(y=run["hist"], line=dict(color=COLORS[run["act"]])))
        fig.update_yaxes(type="log")
        st.plotly_chart(style(fig, height=300, xlabel="epoch", ylabel="training MSE (log)",
                              pi_axis=False), use_container_width=True)
