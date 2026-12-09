# Function Approximation Using Shallow Neural Networks
# Live Deployment Link: https://shallow-nn-approx.streamlit.app/

A one-hidden-layer network learns y = sin(x) on [-2π, 2π]. The project looks at how the number of hidden neurons and the activation function change the fit, and shows how the final curve is just a weighted sum of simple per-neuron shapes.

$$\hat{y}(x) = \sum_{j=1}^{H} v_j\,\phi(w_j x + b_j) + c$$

The bonus part fits the surface f(x1, x2) = sin(x1) cos(x2) with the same network.

## What's in the app

| Tab | Content |
|---|---|
| Overview | Model, setup and the synthetic dataset |
| Experiments | Test MSE vs H for tanh / sigmoid / ReLU, training loss curves |
| Approximation | Target vs predicted curve for any H and activation |
| Neuron contributions | Each neuron's curve and how adding them up rebuilds sin(x) |
| Extrapolation | What happens outside the training range |
| 2D bonus | Target, learned and error surfaces |
| Playground | Train a new model live with your own settings |

## Setup

- 200 random training points, 500 unseen test points, inputs scaled to [-1, 1]
- Adam, lr = 0.01, 4000 full-batch epochs, MSE loss
- H ∈ {1, 2, 3, 4, 6, 8, 16, 32, 64}, activations tanh, sigmoid, ReLU
- 3 seeds per configuration, the run with the lowest training loss is kept

## Main findings

- 1–2 neurons underfit with every activation.
- tanh and sigmoid reach a test MSE around 1e-5 to 1e-4 from H = 6. ReLU needs 32–64 neurons to get close, because it builds curves from straight segments.
- Past H = 16 there is little to gain.
- Inside the training range the fit is very good; outside it the network fails. tanh/sigmoid flatten out and ReLU keeps going in a straight line. The model never learns that sine is periodic.
- The 2D surface needs 10× more data and still ends with a much higher error than the 1D curve.

## Project structure

```
├── app.py                     Streamlit app
├── core.py                    data, model and training loop
├── train.py                   runs all experiments and saves artifacts/experiments.pt
├── artifacts/experiments.pt   trained models, loss histories, test MSE
├── notebooks/ML_02_project2.ipynb
└── requirements.txt
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                    # a few minutes on CPU
streamlit run app.py
```

## Notebook

`notebooks/ML_02_project2.ipynb` contains the full analysis with matplotlib plots. It runs as-is in Google Colab.
