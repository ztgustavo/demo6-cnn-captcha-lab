from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import streamlit as st
import streamlit.components.v1 as components

CLASSES = ["bicycle", "bus", "car", "crosswalk", "hydrant"]
CLASS_PT = {
    "bicycle": "bicicleta",
    "bus": "ônibus",
    "car": "carro",
    "crosswalk": "faixa de pedestres",
    "hydrant": "hidrante",
}
MODEL_LABELS = {
    "baseline": "CNN Padrão (Notebook — 10 épocas)",
    "class_weight": "Com Class Weight p/ car (Exercício 1)",
    "data_aug": "Com Data Augmentation: Flip + Rotação (Exercício 2)",
}
MODEL_SHORT = {
    "baseline": "CNN Padrão",
    "class_weight": "Class Weight",
    "data_aug": "Data Aug",
}
DATA_PATH = Path(__file__).parent / "demo6_eval_data.npz"


@st.cache_resource(show_spinner="Carregando matrizes de avaliação da Demo 6...")
def load_eval_bundle() -> dict[str, Any]:
    raw = np.load(DATA_PATH)
    bundle: dict[str, Any] = {
        "n_train": int(raw["n_train"]),
        "n_valid": int(raw["n_valid"]),
        "n_test": int(raw["n_test"]),
        "n_params": int(raw["n_params"]),
        "train_prev": raw["train_prev"].astype(np.float32),
        "train_multi_pct": float(raw["train_multi_pct"]),
        "train_zero_pct": float(raw["train_zero_pct"]),
        "Y_valid": raw["Y_valid"].astype(np.int32),
        "Y_test": raw["Y_test"].astype(np.int32),
        "models": {},
    }
    for m in ("baseline", "class_weight", "data_aug"):
        Pv = raw[f"P_valid_{m}"].astype(np.float32)
        Pt = raw[f"P_test_{m}"].astype(np.float32)
        # Limiares ótimos por classe calculados APENAS na validação (Exercício 3)
        opt_ths = []
        for j in range(5):
            best_t, best_f = 0.50, -1.0
            for t in np.linspace(0.15, 0.85, 71):
                f = float(f1_score(bundle["Y_valid"][:, j], (Pv[:, j] > t).astype(int), zero_division=0))
                if f > best_f:
                    best_f, best_t = f, float(t)
            opt_ths.append(round(best_t, 2))
        bundle["models"][m] = {
            "P_valid": Pv,
            "P_test": Pt,
            "best_epoch": int(raw[f"best_epoch_{m}"]),
            "opt_thresholds": opt_ths,
            "val_auc": float(roc_auc_score(bundle["Y_valid"], Pv, average="macro")),
            "test_auc": float(roc_auc_score(bundle["Y_test"], Pt, average="macro")),
            "hist": {
                "train_loss": raw[f"hist_{m}_train_loss"].astype(np.float32),
                "val_loss": raw[f"hist_{m}_val_loss"].astype(np.float32),
                "train_auc": raw[f"hist_{m}_train_auc"].astype(np.float32),
                "val_auc": raw[f"hist_{m}_val_auc"].astype(np.float32),
            },
        }
    return bundle


def simula_desafios(
    Y_true: np.ndarray,
    pred: np.ndarray,
    n: int = 3000,
    k: int = 9,
    seed: int = 0,
) -> tuple[float, dict[str, float]]:
    """Reproduz exatamente simula_desafios() do notebook Demo6_CNN_reCAPTCHA.ipynb."""
    rng = np.random.default_rng(seed)
    pos_idx = [np.where(Y_true[:, j] == 1)[0] for j in range(5)]
    neg_idx = [np.where(Y_true[:, j] == 0)[0] for j in range(5)]
    max_pos = min(5, k)
    min_pos = min(2, max_pos - 1) if max_pos > 1 else 1

    passou = 0
    hits_c = np.zeros(5, dtype=int)
    cnt_c = np.zeros(5, dtype=int)
    for _ in range(n):
        c = int(rng.integers(5))
        n_pos = int(rng.integers(min_pos, max_pos)) if max_pos > min_pos else min_pos
        idx = np.concatenate([
            rng.choice(pos_idx[c], n_pos, replace=False),
            rng.choice(neg_idx[c], k - n_pos, replace=False),
        ])
        hit = int((pred[idx, c] == Y_true[idx, c]).all())
        passou += hit
        hits_c[c] += hit
        cnt_c[c] += 1
    per_class = {
        CLASSES[j]: float(hits_c[j] / cnt_c[j]) if cnt_c[j] > 0 else 0.0
        for j in range(5)
    }
    return float(passou / n), per_class


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


@st.cache_data(max_entries=32, show_spinner=False)
def evaluate_configuration(
    model_key: str,
    thresholds: tuple[float, ...],
    grid_k: int,
    n_sim: int = 3000,
    include_decay: bool = True,
) -> dict[str, Any]:
    bundle = load_eval_bundle()
    Yt = bundle["Y_test"]
    m_data = bundle["models"][model_key]
    Pt = m_data["P_test"]

    ths_arr = np.array(thresholds, dtype=np.float32)
    pred = (Pt > ths_arr[None, :]).astype(np.int32)

    acc_label = float((pred == Yt).mean())
    acc_exact = float((pred == Yt).all(axis=1).mean())
    pass_k, per_class_pass = simula_desafios(Yt, pred, n=n_sim, k=grid_k, seed=0)

    # Curva de decaimento por tamanho da grade (k = 1, 4, 6, 9, 12, 16) usando o mesmo n_sim
    k_values = [1, 4, 6, 9, 12, 16]
    k_rates: list[float] = []
    if include_decay:
        for kv in k_values:
            if kv == grid_k:
                k_rates.append(pass_k)
            elif kv == 1:
                k_rates.append(acc_label)
            else:
                r_kv, _ = simula_desafios(Yt, pred, n=n_sim, k=kv, seed=0)
                k_rates.append(r_kv)

    # Tabela por classe
    rows = []
    f1_map = {}
    for j, c in enumerate(CLASSES):
        prec = float(precision_score(Yt[:, j], pred[:, j], zero_division=0))
        rec = float(recall_score(Yt[:, j], pred[:, j], zero_division=0))
        f1 = float(f1_score(Yt[:, j], pred[:, j], zero_division=0))
        auc_c = float(roc_auc_score(Yt[:, j], Pt[:, j]))
        f1_map[c] = f1
        rows.append({
            "Classe": f"{c} ({CLASS_PT[c]})",
            "Prevalência (treino)": f"{bundle['train_prev'][j]:.1%}",
            "Limiar": f"{thresholds[j]:.2f}",
            "Precision": f"{prec:.3f}",
            "Recall": f"{rec:.3f}",
            "F1-Score": f"{f1:.3f}",
            "AUC": f"{auc_c:.3f}",
            f"Passagem k={grid_k}": f"{per_class_pass[c]:.1%}",
        })

    worst_c = min(f1_map, key=f1_map.get)
    best_c = max(f1_map, key=f1_map.get)

    # Co-ocorrência e confusão bus x car
    both_bus_car = int(((Yt[:, 1] == 1) & (Yt[:, 2] == 1)).sum())
    car_err_with_bus = int(((Yt[:, 1] == 1) & (pred[:, 2] != Yt[:, 2])).sum())
    bus_err_with_car = int(((Yt[:, 2] == 1) & (pred[:, 1] != Yt[:, 1])).sum())
    total_err_imgs = int((pred != Yt).any(axis=1).sum())

    return {
        "acc_label": acc_label,
        "acc_exact": acc_exact,
        "pass_k": pass_k,
        "per_class_pass": per_class_pass,
        "k_values": k_values,
        "k_rates": k_rates,
        "class_df": pd.DataFrame(rows),
        "f1_map": f1_map,
        "worst_c": worst_c,
        "best_c": best_c,
        "test_auc": m_data["test_auc"],
        "val_auc": m_data["val_auc"],
        "both_bus_car": both_bus_car,
        "car_err_with_bus": car_err_with_bus,
        "bus_err_with_car": bus_err_with_car,
        "total_err_imgs": total_err_imgs,
    }


# ---------- Raio-X da CNN (cenas geométricas sintéticas originais, 100% livres de direitos autorais) ----------
def make_synthetic_scene(scene_name: str, flip_h: bool = False, rot_deg: int = 0) -> np.ndarray:
    """Gera uma imagem 64x64 sintética em tons de cinza (0..1) representando padrões de rua."""
    img = np.full((64, 64), 0.14, dtype=np.float32)
    if scene_name == "crosswalk":
        # Asfalto com listras paralelas horizontais/perspectiva de faixa de pedestres
        for y in range(10, 56, 9):
            img[y:y + 4, 8:56] = 0.92
    elif scene_name == "bus_car":
        # Silhueta de ônibus grande à esquerda + carro menor à direita (cena multirrótulo!)
        img[14:46, 5:36] = 0.72
        img[18:28, 9:17] = 0.20  # janela 1
        img[18:28, 20:28] = 0.20  # janela 2
        img[44:50, 9:15] = 0.05  # roda 1
        img[44:50, 26:32] = 0.05  # roda 2
        # Carro menor ao fundo/lado direito
        img[32:46, 40:60] = 0.88
        img[26:33, 44:56] = 0.82
        img[28:33, 46:54] = 0.22
        img[44:49, 43:48] = 0.05
        img[44:49, 53:58] = 0.05
    else:  # hydrant
        # Hidrante central vertical com topo arredondado e saídas laterais
        img[20:54, 25:39] = 0.85
        img[14:21, 27:37] = 0.94
        img[11:15, 30:34] = 0.98
        img[27:35, 19:25] = 0.78
        img[27:35, 39:45] = 0.78
        img[52:57, 21:43] = 0.90

    if flip_h:
        img = np.fliplr(img)
    if rot_deg != 0:
        # Rotação por vizinho mais próximo em NumPy puro (sem depender de scipy)
        rad = np.deg2rad(rot_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        h, w = img.shape
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        yy, xx = np.indices((h, w), dtype=np.float32)
        dy, dx = yy - cy, xx - cx
        sy = np.rint(cos_a * dy + sin_a * dx + cy).astype(int)
        sx = np.rint(-sin_a * dy + cos_a * dx + cx).astype(int)
        valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
        out = np.full_like(img, 0.14)
        out[valid] = img[sy[valid], sx[valid]]
        img = out
    return img


KERNELS: dict[str, tuple[np.ndarray, str]] = {
    "horiz": (
        np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32),
        "Bordas horizontais (destaca listras de faixa de pedestres e tetos)",
    ),
    "vert": (
        np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32),
        "Bordas verticais (destaca laterais de hidrante, ônibus e postes)",
    ),
    "contour": (
        np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
        "Detector de contornos (Laplaciano — destaca qualquer mudança brusca)",
    ),
}


def conv2d_relu_maxpool(img: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * img[dy:h - 2 + dy, dx:w - 2 + dx]
    relu_map = np.maximum(0.0, out)
    ph, pw = relu_map.shape[0] // 2, relu_map.shape[1] // 2
    pooled = relu_map[:ph * 2, :pw * 2].reshape(ph, 2, pw, 2).max(axis=(1, 3))
    return relu_map, pooled


# ---------- Gráficos Matplotlib (sempre fechados com plt.close após st.pyplot) ----------
def plot_three_metrics_and_classes(ev: dict[str, Any], grid_k: int):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5))
    fig.patch.set_facecolor("#0e1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#334155")

    # Esquerda: 3 perguntas, 3 acurácias
    labels_3 = ["Por rótulo\n(sim/não)", "Exato (5/5)\nna imagem", f"Passa na grade\n(k={grid_k})"]
    vals_3 = [ev["acc_label"] * 100, ev["acc_exact"] * 100, ev["pass_k"] * 100]
    cols_3 = ["#38bdf8", "#fbbf24", "#f43f5e"]
    bars1 = ax1.bar(labels_3, vals_3, color=cols_3, width=0.52, edgecolor="#0f172a")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Acerto (%)", color="#cbd5e1", fontsize=9)
    ax1.set_title("Mesmo modelo · 3 perguntas · 3 acurácias", color="#f8fafc", fontsize=10, pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.25, color="#94a3b8")
    for b, v in zip(bars1, vals_3):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")

    # Direita: taxa de passagem na grade por classe-alvo
    c_vals = [ev["per_class_pass"][c] * 100 for c in CLASSES]
    c_cols = ["#4ade80" if v >= 60 else ("#fbbf24" if v >= 35 else "#fb7185") for v in c_vals]
    bars2 = ax2.barh(CLASSES, c_vals, color=c_cols, height=0.58)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel(f"Passagem em desafios k={grid_k} (%)", color="#cbd5e1", fontsize=9)
    ax2.set_title(f"Passagem na grade (k={grid_k}) por classe-alvo", color="#f8fafc", fontsize=10, pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.25, color="#94a3b8")
    for b, v in zip(bars2, c_vals):
        ax2.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color="#f8fafc", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_grid_decay(ev: dict[str, Any], grid_k: int):
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")
    ks = np.array(ev["k_values"], dtype=int)
    rates = np.array(ev["k_rates"]) * 100.0
    # Referência teórica ingênua: (acc_label ** k) * 100
    naive = (ev["acc_label"] ** ks) * 100.0

    ax.plot(ks, rates, marker="o", color="#38bdf8", linewidth=2.3, label="Simulação real (3.000 desafios)")
    ax.plot(ks, naive, linestyle="--", color="#94a3b8", linewidth=1.6, label=f"Referência uniforme ({ev['acc_label']:.1%})^k")
    ax.axvline(grid_k, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"Grade ativa (k={grid_k})")
    for x, y in zip(ks, rates):
        if x in (1, 9, 12, 16):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", color="#f8fafc", fontsize=8, fontweight="bold")

    ax.set_ylim(0, 108)
    ax.set_xticks(ks)
    ax.set_xlabel("Número de imagens na grade (k)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Taxa de passagem (%)", color="#cbd5e1", fontsize=9)
    ax.set_title("Exercício 4: queda da passagem ao aumentar a grade", color="#f8fafc", fontsize=9.8, pad=8)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    fig.tight_layout()
    return fig


def plot_training_curves(hist: dict[str, np.ndarray], model_title: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.2))
    fig.patch.set_facecolor("#0e1117")
    ep = np.arange(1, len(hist["train_loss"]) + 1)

    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#334155")

    ax1.plot(ep, hist["train_loss"], marker="o", markersize=4, color="#38bdf8", linewidth=2, label="Treino")
    ax1.plot(ep, hist["val_loss"], marker="s", markersize=4, color="#f59e0b", linewidth=2, label="Validação")
    ax1.set_title(f"Perda (binary_crossentropy) — {model_title}", color="#f8fafc", fontsize=9.5)
    ax1.set_xlabel("Época", color="#cbd5e1", fontsize=8.5)
    ax1.set_ylabel("Loss (menor = melhor)", color="#cbd5e1", fontsize=8.5)
    ax1.set_xticks(ep)
    ax1.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax2.plot(ep, hist["train_auc"], marker="o", markersize=4, color="#38bdf8", linewidth=2, label="Treino")
    ax2.plot(ep, hist["val_auc"], marker="s", markersize=4, color="#4ade80", linewidth=2, label="Validação")
    ax2.set_title(f"AUC Macro (multirrótulo) — {model_title}", color="#f8fafc", fontsize=9.5)
    ax2.set_xlabel("Época", color="#cbd5e1", fontsize=8.5)
    ax2.set_ylabel("AUC (maior = melhor)", color="#cbd5e1", fontsize=8.5)
    ax2.set_xticks(ep)
    ax2.set_ylim(0.78, 1.0)
    ax2.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8, loc="lower right")

    fig.tight_layout()
    return fig


def plot_cnn_xray(img: np.ndarray, relu_map: np.ndarray, pooled: np.ndarray, kernel_lbl: str):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    fig.patch.set_facecolor("#0e1117")
    vmax_act = max(2.5, float(relu_map.max()))
    titles = [
        f"1. Entrada sintética ({img.shape[0]}×{img.shape[1]})",
        f"2. Conv2D(3×3) + ReLU (média={relu_map.mean():.2f})",
        f"3. MaxPooling 2×2 (média={pooled.mean():.2f})",
    ]
    cmaps = ["gray", "inferno", "inferno"]
    ranges = [(0.0, 1.0), (0.0, vmax_act), (0.0, vmax_act)]
    for ax, arr, ttl, cm, (lo, hi) in zip(axes, [img, relu_map, pooled], titles, cmaps, ranges):
        ax.imshow(arr, cmap=cm, vmin=lo, vmax=hi)
        ax.set_title(ttl, color="#f8fafc", fontsize=9, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#334155")
    fig.suptitle(f"Filtro ativo: {kernel_lbl}", color="#fbbf24", fontsize=8.8, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# ---------- Estado da Sessão e Callbacks (zero st.rerun) ----------
TOUR_TOTAL_STEPS = 8
TOUR_META = {
    1: "Mesmo modelo, três perguntas, três acurácias (92,7% → 70,3% → 51,7%)",
    2: "Risco desigual por classe (77% vs 14%) & Grade 3×3 vs 4×4 (Ex. 4)",
    3: "Multirrótulo, Prevalência Real e por que 'car' é a pior classe",
    4: "Exercício 1: Class Weight para 'car' e o efeito na calibração",
    5: "Exercício 2: Data Augmentation, overfitting e rotação na faixa",
    6: "Exercício 3: Limiar por classe otimizado na validação",
    7: "Raio-X da CNN: Conv2D, ReLU, MaxPooling e Sigmoid × Softmax",
    8: "Avaliação Defensiva (Ex. 5), Grade 4×4 e Histórico de Experimentos",
}


def init_state(bundle: dict[str, Any]) -> None:
    defaults: dict[str, Any] = {
        "model_key": "baseline",
        "grid_k": 9,
        "th_mode": "fixed",  # fixed | opt | custom
        "th_bicycle": 0.50,
        "th_bus": 0.50,
        "th_car": 0.50,
        "th_crosswalk": 0.50,
        "th_hydrant": 0.50,
        "xray_scene": "crosswalk",
        "xray_kernel": "horiz",
        "xray_flip": False,
        "xray_rot": 0,
        "tour_step": 0,
        "tour_scroll_nonce": 0,
        "tour_last_scrolled": 0,
        "tour_q5": None,
        "history": [],
        "last_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def set_custom_thresholds(ths: list[float]) -> None:
    for c, v in zip(CLASSES, ths):
        st.session_state[f"th_{c}"] = float(v)


def apply_preset(n: int) -> None:
    bundle = load_eval_bundle()
    if n == 1:
        st.session_state.model_key = "baseline"
        st.session_state.grid_k = 9
        st.session_state.th_mode = "fixed"
        set_custom_thresholds([0.50] * 5)
    elif n == 2:
        st.session_state.model_key = "class_weight"
        st.session_state.grid_k = 9
        st.session_state.th_mode = "fixed"
        set_custom_thresholds([0.50] * 5)
    elif n == 3:
        st.session_state.model_key = "data_aug"
        st.session_state.grid_k = 9
        st.session_state.th_mode = "fixed"
        set_custom_thresholds([0.50] * 5)
    elif n == 4:
        st.session_state.model_key = "baseline"
        st.session_state.grid_k = 16
        st.session_state.th_mode = "opt"
        set_custom_thresholds(bundle["models"]["baseline"]["opt_thresholds"])


def tour_go(step: int) -> None:
    bundle = load_eval_bundle()
    step = max(0, min(TOUR_TOTAL_STEPS, int(step)))
    st.session_state.tour_step = step
    st.session_state.tour_scroll_nonce = int(st.session_state.tour_scroll_nonce) + 1
    if step in (1, 2, 3):
        apply_preset(1)
    elif step == 4:
        apply_preset(2)
    elif step == 5:
        apply_preset(3)
    elif step == 6:
        st.session_state.model_key = "baseline"
        st.session_state.grid_k = 9
        st.session_state.th_mode = "opt"
        set_custom_thresholds(bundle["models"]["baseline"]["opt_thresholds"])
    elif step == 7:
        apply_preset(1)
        st.session_state.xray_scene = "crosswalk"
        st.session_state.xray_kernel = "horiz"
        st.session_state.xray_flip = False
        st.session_state.xray_rot = 0
    elif step == 8:
        apply_preset(4)


def start_tour() -> None:
    st.session_state.tour_q5 = None
    tour_go(1)


def end_tour() -> None:
    st.session_state.tour_step = 0


def render_tour_card(
    step: int,
    badge: str,
    title: str,
    body_html: str,
    concept_html: str,
    mission_html: str = "",
) -> None:
    mission_block = f'<div class="tour-mission">{mission_html}</div>' if mission_html else ""
    st.markdown(
        '<div id="tour-active-step"></div>'
        '<div class="tour-spot">'
        f'<div class="tour-head"><span class="tour-badge">🧭 TOUR GUIADO · {badge}</span>'
        f'<span class="tour-step-pill">Passo {step} de {TOUR_TOTAL_STEPS}</span></div>'
        f'<div class="tour-title">{title}</div>'
        f'<div class="tour-body">{body_html}</div>'
        f'<div class="tour-concept">{concept_html}</div>'
        + mission_block
        + '</div>',
        unsafe_allow_html=True,
    )
    n1, n2, n3 = st.columns([1.0, 1.4, 0.9])
    with n1:
        st.button(
            "⬅️ Passo anterior",
            key=f"d6_step_{step}_prev",
            use_container_width=True,
            disabled=(step <= 1),
            on_click=tour_go,
            args=(step - 1,),
        )
    with n2:
        if step < TOUR_TOTAL_STEPS:
            st.button(
                f"Próximo passo ({step + 1}/{TOUR_TOTAL_STEPS}) ➡️",
                key=f"d6_step_{step}_next",
                type="primary",
                use_container_width=True,
                on_click=tour_go,
                args=(step + 1,),
            )
        else:
            if st.button("🧠 Abrir Quiz no Guia de Estudo", key="d6_step_final_quiz", type="primary", use_container_width=True):
                show_study_guide()
    with n3:
        st.button("✖️ Sair do tour", key=f"d6_step_{step}_exit", use_container_width=True, on_click=end_tour)


def render_kpi_grid(
    ev: dict[str, Any],
    grid_k: int,
    focus_keys: set[str] | None = None,
) -> None:
    grid_lbl = {9: "3×3", 12: "4×3", 16: "4×4"}.get(grid_k, f"k={grid_k}")
    wc, bc = ev["worst_c"], ev["best_c"]
    cards = [
        ("lbl", "Acerto por Rótulo", f"{ev['acc_label']:.1%}", "accent", "Cada sim/não (5 por imagem)"),
        ("ex", "Acerto Exato (5/5)", f"{ev['acc_exact']:.1%}", "warn", "Os 5 rótulos certos juntos"),
        ("pass", f"Passa na Grade ({grid_lbl})", f"{ev['pass_k']:.1%}", "bad", f"Todas as {grid_k} respostas certas"),
        ("auc", "AUC Teste (Macro)", f"{ev['test_auc']:.3f}", "good", "Ranking médio nas 5 classes"),
        ("worst", f"Pior Classe ({wc})", f"F1 {ev['f1_map'][wc]:.3f}", "bad", f"Grade {grid_lbl}: {ev['per_class_pass'][wc]:.1%}"),
        ("best", f"Melhor Classe ({bc})", f"F1 {ev['f1_map'][bc]:.3f}", "good", f"Grade {grid_lbl}: {ev['per_class_pass'][bc]:.1%}"),
    ]
    parts = ['<div class="kpi-grid">']
    for k, lbl, val, vcls, sub in cards:
        if focus_keys is None:
            cls, tag = "kpi-card", ""
        elif k in focus_keys:
            cls, tag = "kpi-card kpi-focus", '<span class="kpi-tag">FOCO DO TOUR</span>'
        else:
            cls, tag = "kpi-card kpi-dim", ""
        val_cls = f"kpi-val {vcls}".strip()
        parts.append(
            f'<div class="{cls}">'
            f'<div class="kpi-top"><span class="kpi-lbl">{lbl}</span>{tag}</div>'
            f'<div class="{val_cls}">{val}</div>'
            f'<div class="kpi-sub">{sub}</div></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


@st.dialog("📘 Guia de Estudo — Demo 6: CNN Multirrótulo & Avaliação Defensiva de CAPTCHA", width="large")
def show_study_guide() -> None:
    tab_flow, tab_sim, tab_quiz = st.tabs([
        "📖 Conceitos e Fundamentos",
        "🎛️ Como usar o Simulador",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### 1. Por que testar uma CNN contra um CAPTCHA de imagens?
            Um CAPTCHA visual ("marque os quadrados com ônibus") pressupõe que reconhecer objetos em imagens é fácil para humanos e difícil para máquinas.
            As **Redes Convolucionais (CNNs)** quebraram essa premissa: já em 2013, Goodfellow et al. (Google, arXiv:1312.6082) relataram **99,8%** na transcrição da categoria mais difícil de texto distorcido do reCAPTCHA.

            Na Demo 6 fazemos uma **avaliação defensiva** sobre imagens estáticas públicas (`ReCAPTCHAv2-29k`, **29.568 imagens `100×100` RGB**, 5 classes: `bicycle`, `bus`, `car`, `crosswalk`, `hydrant`): se uma CNN pequena de apenas **1,37 milhão de parâmetros** treinada em minutos já resolve metade dos desafios `3×3` simulados (e mais de 77% dos desafios de hidrante), **a imagem sozinha não é mais uma defesa confiável**.

            > **Uso responsável e direitos autorais:** este laboratório não se conecta a serviços reais, não automatiza navegadores e não redistribui imagens da base (que pertencem ao Google) nem pesos treinados — opera exclusivamente sobre as matrizes numéricas de avaliação (`Y_valid`, `Y_test` e probabilidades) e cenas geométricas sintéticas no Raio-X da CNN.

            ---

            ### 2. Glossário de Deep Learning & Métricas da Demo 6
            - **CNN (*Convolutional Neural Network*):** rede neural especializada em imagens. Em vez de tratar cada pixel isoladamente, desliza pequenos filtros (`Conv2D`) pela imagem inteira para detectar bordas, listras e formas.
            - **Filtro (`kernel` 3×3) + `ReLU`:** uma pequena matriz de pesos multiplicada sobre cada região 3×3 da imagem; a ativação **`ReLU`** (`max(0, z)`) zera valores negativos e mantém apenas os sinais positivos detectados pelo filtro.
            - **`MaxPooling2D (2×2)`:** reduz a altura e largura do mapa pela metade ficando com o **maior valor** de cada bloco 2×2 — diminui o número de parâmetros e dá robustez a pequenos deslocamentos do objeto.
            - **`Dropout (0,3 / 0,4)`:** durante o treino, desliga aleatoriamente uma fração dos neurônios a cada lote para impedir que a rede decore o treino (*overfitting*).
            - **`Flatten` + `Dense`:** `Flatten` achata os mapas 2D extraídos pelas convoluções em um vetor 1D (`12.800` valores); as camadas totalmente conectadas (`Dense(100)` → `Dense(5)`) combinam todos esses padrões para produzir a previsão final.
            - **Otimizador `Adam` e `Época`:** `Adam` ajusta automaticamente os pesos da rede a cada lote para reduzir a perda (`binary_crossentropy`); cada **época** equivale a uma passagem completa por todas as `23.654` imagens de treino (`10 épocas` no notebook).
            - **Classificação Multirrótulo (`Sigmoid` + `binary_crossentropy`) vs Multiclasse (`Softmax`):** aqui **21,0%** das imagens possuem **2 ou mais classes ao mesmo tempo** (ex.: `bus` e `car` na mesma rua). Por isso a camada final usa **5 saídas `sigmoid`** independentes (cada uma entre `0` e `1`, sem obrigar a somar `100%`) e perda **`binary_crossentropy`** — diferente de `softmax`, que força uma única classe vencedora.
            - **`Precision`, `Recall` e `F1-Score`:** **Precision** mede, entre as imagens que a rede marcou como positivas, quantas realmente eram; **Recall** mede, entre todas as imagens positivas reais, quantas a rede encontrou; **F1-Score** é a média harmônica que equilibra os dois.
            - **Três perguntas, três acurácias (o ponto central):**
              1. **Acerto por rótulo (`92,7%`):** média das 5 respostas sim/não isoladas por imagem — parece altíssimo porque cada classe negativa fácil infla a média.
              2. **Acerto exato (`70,3%`):** exige que todos os **5 rótulos** da imagem estejam certos simultaneamente.
              3. **Passagem na grade `3×3` (`51,7%`):** exige que todas as **9 respostas** da grade estejam certas — qualquer único erro reprova a tentativa!
            - **`class_weight` (Exercício 1):** multiplica o peso do erro de uma classe na função de perda para forçar a rede a prestar mais atenção nela (aumenta Recall, mas desloca a calibração de probabilidades e pode derrubar a Precision se o limiar continuar em `0,50`).
            - **Data Augmentation (Exercício 2):** aplica transformações (`RandomFlip`, `RandomRotation`) apenas no treino para criar variedade e dificultar a decoreba (*overfitting*) — mas deve respeitar a física da cena (girar uma faixa de pedestres altera a orientação esperada!).
            - **ROC-AUC (multirrótulo):** qualidade média do ranking de probabilidades nas 5 classes (`0,5` = acaso, `1,0` = separação perfeita), independente do limiar escolhido.
            """
        )

    with tab_sim:
        st.markdown(
            """
            ### 🎛️ Mapa completo do simulador (inclui os 5 exercícios do notebook)
            > 💡 Para acompanhar o roteiro interativo passo a passo diretamente sobre os gráficos e tabelas, feche esta janela e clique no botão âmbar **`🧭 Tour Guiado (Passo a passo)`** no topo da página.

            #### 1. Os 4 Cenários (Presets)
            - **1. CNN Padrão (`0,50`, `3×3`):** reproduz a CNN de 1,37M parâmetros do notebook (`92,7%` rótulo · `70,3%` exato · `51,7%` grade `3×3`).
            - **2. Class Weight p/ `car` (Exercício 1):** mostra o modelo treinado com peso maior para `car` (Recall sobe para `95,0%`, mas Precision cai para `58,5%` em `0,50` — teste alternar para *Limiar otimizado* para ver a recuperação!).
            - **3. Data Augmentation (Exercício 2):** modelo treinado com `RandomHorizontalFlip` + `RandomRotation(±15°)` — compare as curvas de treino × validação (regularização mais forte no treino) e a queda na Precision de `crosswalk`.
            - **4. Limiar por Classe + `4×4` (Ex. 3 e 4):** aplica limiares otimizados na validação sobre a grade `4×4` (`k = 16`).

            #### 2. Controles em Tempo Real (sobre as 2.957 imagens reais de teste)
            - **Modelo treinado:** alterne entre as 3 CNNs treinadas.
            - **Tamanho da grade (`3×3`, `4×3`, `4×4` — Exercício 4):** roda `simula_desafios()` ao vivo e mostra o decaimento por classe-alvo e por `k`.
            - **Limiares por classe (Exercício 3):** escolha `Fixo 0,50`, `Otimizado na validação` ou `Personalizado` para mover os 5 sliders independentemente.

            #### 3. Raio-X da CNN (Seção 4)
            - Escolha uma cena sintética (`Faixa de Pedestres`, `Ônibus + Carro`, `Hidrante`), troque o filtro `Conv2D(3×3)`, teste `Flip`/`Rotação` e compare a saída `Sigmoid` vs `Softmax`.
            """
        )

    with tab_quiz:
        st.markdown("### 🧠 Teste seu entendimento *(marque uma alternativa para ver o feedback na hora)*")
        quiz_items = [
            {
                "pergunta": "Na Demo 6, por que a camada de saída usa 5 neurônios com ativação `sigmoid` + `binary_crossentropy`, em vez de `softmax` + `categorical_crossentropy`?",
                "opcoes": [
                    "Porque `sigmoid` é sempre mais rápido de calcular que `softmax`",
                    "Porque uma mesma imagem pode conter mais de uma classe ao mesmo tempo (21% têm 2+ rótulos), então cada classe precisa ser uma pergunta sim/não independente",
                    "Porque `softmax` só funciona quando há exatamente 2 classes",
                ],
                "correta": "Porque uma mesma imagem pode conter mais de uma classe ao mesmo tempo (21% têm 2+ rótulos), então cada classe precisa ser uma pergunta sim/não independente",
                "explicacao": "`softmax` força as probabilidades das 5 classes a somarem 100% (uma única vencedora). Em classificação multirrótulo (ex.: ônibus + carro juntos), cada saída `sigmoid` varia independentemente de 0 a 1.",
            },
            {
                "pergunta": "A mesma CNN obteve 92,7% de acerto por rótulo, 70,3% de acerto exato na imagem e 51,7% de passagem em desafios 3×3. Por que o número cai tanto?",
                "opcoes": [
                    "Porque os dados de teste foram trocados entre as três medições",
                    "Porque cada exigência compõe erros: acertar 1 resposta sim/não é fácil, acertar 5 simultâneas na imagem é mais difícil, e acertar todas as 9 imagens de uma grade 3×3 multiplica a chance de errar pelo menos uma",
                    "Porque o acerto por rótulo ignora as classes negativas",
                ],
                "correta": "Porque cada exigência compõe erros: acertar 1 resposta sim/não é fácil, acertar 5 simultâneas na imagem é mais difícil, e acertar todas as 9 imagens de uma grade 3×3 multiplica a chance de errar pelo menos uma",
                "explicacao": "A métrica correta em segurança é a do sistema (passar no desafio), não a acurácia média por rótulo — um único erro entre 9 quadrados já faz a tentativa falhar.",
            },
            {
                "pergunta": "A classe `car` aparece em 37,2% do treino (a mais frequente) e ainda assim tem o pior F1 (0,732) e apenas 14,4% de passagem no 3×3. Qual é a principal causa?",
                "opcoes": [
                    "Carros são raros demais para a CNN aprender",
                    "Carros aparecem frequentemente parciais ou ao fundo em cenas de ônibus e rua (251 imagens de teste têm `bus + car`), gerando confusão e ambiguidade visual",
                    "A camada `MaxPooling2D` apaga exclusivamente objetos da classe `car`",
                ],
                "correta": "Carros aparecem frequentemente parciais ou ao fundo em cenas de ônibus e rua (251 imagens de teste têm `bus + car`), gerando confusão e ambiguidade visual",
                "explicacao": "Volume alto não garante facilidade quando a classe aparece cortada ao fundo de outras cenas — na base de teste, ocorrem 306 erros em `car` justamente em imagens que contêm `bus`.",
            },
            {
                "pergunta": "No Exercício 1 (`class_weight` com peso maior para `car`), com limiar fixo 0,50, o Recall de `car` subiu para 95,0%, mas a taxa 3×3 caiu de 51,7% para 48,4%. Por quê?",
                "opcoes": [
                    "Porque dar peso maior à classe positiva deslocou as probabilidades para cima, elevando falsos positivos de `car` (Precision caiu para 58,5%) até o limiar ser recalibrado na validação",
                    "Porque `class_weight` reduziu o número de parâmetros da CNN",
                    "Porque `class_weight` impede o uso de `Adam`",
                ],
                "correta": "Porque dar peso maior à classe positiva deslocou as probabilidades para cima, elevando falsos positivos de `car` (Precision caiu para 58,5%) até o limiar ser recalibrado na validação",
                "explicacao": "Pesos na perda alteram a calibração da saída `sigmoid`: ao recalibrar o limiar de `car` para `0,64` na validação, o modelo recupera 70,0% de acerto exato e 51,6% no 3×3.",
            },
            {
                "pergunta": "No Exercício 2 (*Data Augmentation*), por que o notebook alerta: 'faz sentido girar uma faixa de pedestres'?",
                "opcoes": [
                    "Porque imagens rotacionadas não cabem na GPU",
                    "Porque transformações de aumento de dados precisam preservar a realidade do problema — rotações excessivas podem deformar padrões orientados (como listras horizontais de faixa) e reduzir a Precision dessa classe",
                    "Porque `RandomRotation` apaga os rótulos multirrótulo",
                ],
                "correta": "Porque transformações de aumento de dados precisam preservar a realidade do problema — rotações excessivas podem deformar padrões orientados (como listras horizontais de faixa) e reduzir a Precision dessa classe",
                "explicacao": "Nos dados reais, `data_aug` dificultou a decoreba no treino e elevou a AUC de teste (0,9654) e a passagem geral (52,6% no 3×3), mas reduziu a Precision de `crosswalk` de 94,8% para 89,8%.",
            },
            {
                "pergunta": "Qual é a principal conclusão defensiva da Demo 6 (Exercício 5)?",
                "opcoes": [
                    "Basta aumentar a grade de 3×3 para 4×4 para tornar o CAPTCHA visual definitivo",
                    "Defesas baseadas apenas na dificuldade visual para IA têm prazo de validade; na prática é preciso combinar sinais comportamentais/risco, limitação de taxa, atestação e defesas adversariais",
                    "CNNs só conseguem acertar hidrantes e nunca ameaçam outros desafios visuais",
                ],
                "correta": "Defesas baseadas apenas na dificuldade visual para IA têm prazo de validade; na prática é preciso combinar sinais comportamentais/risco, limitação de taxa, atestação e defesas adversariais",
                "explicacao": "Mesmo em 4×4 (16 imagens), a CNN pequena ainda passa em ~43–46% das tentativas (e mais de 70% em hidrantes), enquanto grades gigantes punem usuários legítimos.",
            },
        ]

        acertos = 0
        respondidas = 0
        for idx, q in enumerate(quiz_items, 1):
            choice = st.radio(
                f"**{idx}. {q['pergunta']}**",
                options=q["opcoes"],
                index=None,
                key=f"d6_quiz_{idx}",
            )
            if choice is not None:
                respondidas += 1
                if choice == q["correta"]:
                    acertos += 1
                    st.success(f"**Correto.** {q['explicacao']}")
                else:
                    st.error(f"**Incorreto.** Resposta certa: **{q['correta']}**. {q['explicacao']}")

        if respondidas > 0:
            st.info(f"**Seu placar até agora:** {acertos} de {respondidas} respondidas corretas (total: {len(quiz_items)} perguntas).")
        else:
            st.info(
                "**Para levar da Demo 6:** multirrótulo usa `sigmoid` + `binary_crossentropy` · "
                "a métrica de segurança (passar na grade) é muito mais dura que a acurácia por rótulo · "
                "segurança que depende apenas de uma limitação da IA tem prazo de validade."
            )


def render_app() -> None:
    st.set_page_config(
        page_title="Demo 6 — CNN Multirrótulo & Avaliação Defensiva de CAPTCHA",
        page_icon="🧠",
        layout="wide",
    )
    bundle = load_eval_bundle()
    init_state(bundle)

    st.markdown(
"""<style>
.block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
    margin: 8px 0 14px;
    width: 100%;
}
@media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) {
    .block-container { padding-top: 1.1rem; padding-left: 0.9rem; padding-right: 0.9rem; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
}
.kpi-card {
    background: #161b26; border: 1px solid #2b354b; border-radius: 10px;
    padding: 10px 12px; min-width: 0; transition: opacity 0.2s ease, border-color 0.2s ease;
}
.kpi-card.kpi-focus {
    background: #1b1d26; border: 2px solid #f59e0b; box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
}
.kpi-card.kpi-dim { opacity: 0.42; }
.kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 4px; }
.kpi-tag {
    background: #3b2806; border: 1px solid #f59e0b; color: #fde68a;
    font-size: 0.58rem; font-weight: 700; padding: 1px 5px; border-radius: 999px; white-space: nowrap;
}
.kpi-lbl { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.03em; font-weight: 600; }
.kpi-val { font-size: 1.44rem; font-weight: 700; line-height: 1.2; margin: 3px 0 2px; font-variant-numeric: tabular-nums; color: #f8fafc; }
.kpi-val.accent { color: #38bdf8; }
.kpi-val.good { color: #4ade80; }
.kpi-val.bad { color: #fb7185; }
.kpi-val.warn { color: #fbbf24; }
.kpi-sub { font-size: 0.72rem; color: #94a3b8; line-height: 1.25; }

.gloss-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 6px 0 12px; }
@media (max-width: 1024px) { .gloss-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.gloss-card {
    background: #131b2e; border: 1px solid #263554; border-radius: 9px;
    padding: 8px 10px; font-size: 0.78rem; line-height: 1.32; color: #cbd5e1;
}
.gloss-card strong { color: #38bdf8; display: block; margin-bottom: 2px; font-size: 0.8rem; }

[class*="st-key-btn_guide"] button {
    background: #172a46 !important; border-color: #38bdf8 !important; color: #e0f2fe !important;
}
[class*="st-key-btn_guide"] button:hover {
    background: #1e3a5f !important; border-color: #7dd3fc !important;
}
[class*="st-key-btn_tour"] button {
    background: #362506 !important; border-color: #f59e0b !important; color: #fef3c7 !important; font-weight: 600 !important;
}
[class*="st-key-btn_tour"] button:hover {
    background: #4b3308 !important; border-color: #fbbf24 !important;
}
.tour-bar {
    background: #231a08; border: 1.5px solid #f59e0b; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 10px 14px; margin: 8px 0 10px;
}
.tour-bar-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }
.tour-bar-title { font-size: 0.94rem; font-weight: 700; color: #fef3c7; }
.tour-progress-bg { height: 6px; background: #3b2d13; border-radius: 999px; overflow: hidden; margin-top: 6px; }
.tour-progress-fg { height: 100%; background: linear-gradient(90deg, #f59e0b, #fbbf24); border-radius: 999px; }
.tour-spot {
    background: #211808; border: 1.5px dashed #f59e0b; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 13px 16px; margin: 10px 0 12px;
}
.tour-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 7px; }
.tour-badge {
    background: #3b2806; border: 1px solid #f59e0b; color: #fde68a;
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 3px 9px; border-radius: 999px;
}
.tour-step-pill { font-size: 0.76rem; color: #fcd34d; font-weight: 600; }
.tour-title { font-size: 1.02rem; font-weight: 700; color: #fffbeb; margin-bottom: 6px; }
.tour-body { font-size: 0.89rem; line-height: 1.52; color: #f1f5f9; margin-bottom: 9px; }
.tour-concept {
    background: rgba(245, 158, 11, 0.10); border-left: 3px solid #fbbf24; border-radius: 6px;
    padding: 8px 11px; font-size: 0.85rem; line-height: 1.5; color: #fef3c7;
}
.tour-mission {
    background: rgba(251, 191, 36, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); border-radius: 6px;
    padding: 8px 11px; margin-top: 9px; font-size: 0.86rem; line-height: 1.48; color: #fffbeb;
}
.sig-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px;
}
@media (max-width: 640px) { .sig-grid { grid-template-columns: minmax(0, 1fr); } }
.sig-card {
    background: #131b2e; border: 1px solid #263554; border-radius: 9px;
    padding: 10px 12px; font-size: 0.82rem; color: #cbd5e1; line-height: 1.45;
}
.sig-card strong { color: #38bdf8; }
</style>""",
        unsafe_allow_html=True,
    )

    st.title("🧠 Lab Interativo — Demo 6: CNN Multirrótulo & Avaliação Defensiva de CAPTCHA")
    st.caption(
        "Material complementar de estudo baseado na **Aula 3 — AI & Robotics Trends** (MBA Cyber Security — FIAP), "
        "do **Prof. Dr. Ahirton Lopes** "
        "([repositório original](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) · "
        "[notebook Demo 6](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo6_CNN_reCAPTCHA.ipynb)). "
        "Avaliação estritamente defensiva e educacional (sem conexão a serviços reais, sem imagens de terceiros e sem pesos distribuídos)."
    )

    # Identifica preset ativo
    mk = st.session_state.model_key
    gk = int(st.session_state.grid_k)
    tm = st.session_state.th_mode
    active_preset = None
    if mk == "baseline" and gk == 9 and tm == "fixed":
        active_preset = 1
    elif mk == "class_weight" and gk == 9 and tm == "fixed":
        active_preset = 2
    elif mk == "data_aug" and gk == 9 and tm == "fixed":
        active_preset = 3
    elif mk == "baseline" and gk == 16 and tm == "opt":
        active_preset = 4

    # Linha 1: Ferramentas de estudo
    tour_step = int(st.session_state.tour_step)
    s1, s2, s3 = st.columns([1.45, 1.35, 0.7])
    with s1:
        if tour_step == 0:
            st.button(
                "🧭 Tour Guiado (Passo a passo)",
                key="btn_tour_start",
                use_container_width=True,
                on_click=start_tour,
                help="Roteiro guiado em 8 passos: 3 acurácias, grades 3×3 vs 4×4, multirrótulo, class_weight, data augmentation, limiares e Raio-X da CNN.",
            )
        else:
            st.button(
                f"✖️ Encerrar Tour Guiado ({tour_step}/{TOUR_TOTAL_STEPS})",
                key="btn_tour_stop",
                use_container_width=True,
                on_click=end_tour,
                help="Sai do modo guiado e volta para exploração livre.",
            )
    with s2:
        if st.button("📘 Guia de Estudo & Quiz", key="btn_guide_d6", use_container_width=True, help="Abre conceitos completos de CNN, manual do simulador e quiz de múltipla escolha."):
            show_study_guide()
    with s3:
        show_glossary = st.toggle("Glossário", key="toggle_glossary", value=False, help="Mostra os 8 termos-chave da Demo 6.")

    # Linha 2: 4 Cenários da aula
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.button(
            "1. CNN Padrão (0,50 · 3×3)",
            key="p_btn_1",
            use_container_width=True,
            type="primary" if active_preset == 1 else "secondary",
            on_click=apply_preset,
            args=(1,),
            help="Configuração original do notebook: CNN de 1,37M parâmetros, 10 épocas, limiar 0,50, grade 3×3.",
        )
    with b2:
        st.button(
            "2. Class Weight p/ car (Ex. 1)",
            key="p_btn_2",
            use_container_width=True,
            type="primary" if active_preset == 2 else "secondary",
            on_click=apply_preset,
            args=(2,),
            help="Exercício 1: CNN treinada com peso extra na perda da classe 'car' (veja o efeito no Recall e na Precision).",
        )
    with b3:
        st.button(
            "3. Data Augmentation (Ex. 2)",
            key="p_btn_3",
            use_container_width=True,
            type="primary" if active_preset == 3 else "secondary",
            on_click=apply_preset,
            args=(3,),
            help="Exercício 2: CNN treinada com RandomHorizontalFlip + RandomRotation (±15°) para reduzir overfitting.",
        )
    with b4:
        st.button(
            "4. Limiar Otim. + 4×4 (Ex. 3–4)",
            key="p_btn_4",
            use_container_width=True,
            type="primary" if active_preset == 4 else "secondary",
            on_click=apply_preset,
            args=(4,),
            help="Exercícios 3 e 4: limiares otimizados por classe na validação testados em grades 4×4 (16 imagens).",
        )

    if tour_step > 0:
        t_title = TOUR_META[tour_step]
        pct = int(round((tour_step / TOUR_TOTAL_STEPS) * 100))
        st.markdown(
            '<div class="tour-bar">'
            f'<div class="tour-bar-top"><span class="tour-bar-title">🧭 MODO TOUR GUIADO — Passo {tour_step} de {TOUR_TOTAL_STEPS}: {t_title}</span>'
            f'<a href="#tour-active-step" style="color:#fde68a;font-size:0.80rem;font-weight:700;text-decoration:underline;">Ir para o bloco em destaque ↓</a></div>'
            f'<div class="tour-progress-bg"><div class="tour-progress-fg" style="width:{pct}%;"></div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    glossary_slot = st.empty()
    if show_glossary:
        glossary_slot.markdown(
            '<div class="gloss-grid">'
            '<div class="gloss-card"><strong>CNN (Conv2D + ReLU)</strong>Desliza filtros 3×3 pela imagem inteira para detectar bordas, listras e formas; ReLU zera ativações negativas.</div>'
            '<div class="gloss-card"><strong>MaxPooling 2×2</strong>Fica com o maior valor de cada bloco 2×2, reduzindo parâmetros e ganhando robustez a pequenos deslocamentos.</div>'
            '<div class="gloss-card"><strong>Dropout (0,3 / 0,4)</strong>Desliga neurônios ao acaso no treino para forçar redundância e evitar que a rede decore (overfitting).</div>'
            '<div class="gloss-card"><strong>Multirrótulo (Sigmoid)</strong>5 saídas sim/não independentes (0 a 1). Permite detectar ônibus e carro na mesma foto, ao contrário de Softmax.</div>'
            '<div class="gloss-card"><strong>Acerto por Rótulo vs Exato</strong>Por rótulo mede cada sim/não isolado (92,7%); Exato exige acertar todos os 5 rótulos juntos na mesma imagem (70,3%).</div>'
            '<div class="gloss-card"><strong>Passagem na Grade (k)</strong>Exige acertar todas as k imagens (9, 12 ou 16) do desafio: um único erro reprova a tentativa.</div>'
            '<div class="gloss-card"><strong>Class Weight (Ex. 1)</strong>Aumenta o peso do erro de uma classe no treino; eleva Recall mas exige recalibrar o limiar para conter falsos positivos.</div>'
            '<div class="gloss-card"><strong>Data Augmentation (Ex. 2)</strong>Aplica espelhamento e rotação apenas no treino para gerar variedade, dificultar a decoreba e melhorar a generalização.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Controles em tempo real (sobre as probabilidades reais das 2.957 imagens de teste!)
    c1, c2, c3 = st.columns([1.35, 1.0, 1.25])
    with c1:
        model_key = st.selectbox(
            "Modelo CNN treinado (1,37M parâmetros · 10 épocas)",
            options=["baseline", "class_weight", "data_aug"],
            format_func=lambda m: MODEL_LABELS[m],
            key="model_key",
            help="Resultados reais das 3 variações da arquitetura do notebook treinadas sobre as 23.654 imagens de treino.",
        )
    with c2:
        grid_k = st.select_slider(
            "Tamanho da grade simulada (Ex. 4)",
            options=[9, 12, 16],
            format_func=lambda k: {9: "3×3 (9)", 12: "4×3 (12)", 16: "4×4 (16)"}[k],
            key="grid_k",
            help="Número de imagens em cada desafio simulado (simula_desafios). Todas as k respostas precisam estar certas.",
        )
    with c3:
        th_mode = st.selectbox(
            "Limiar de decisão por classe (Ex. 3)",
            options=["fixed", "opt", "custom"],
            format_func=lambda v: {
                "fixed": "Fixo 0,50 para todas as classes",
                "opt": "Otimizado por classe na validação (Ex. 3)",
                "custom": "Personalizado (ajustar 5 sliders)",
            }[v],
            key="th_mode",
            help="No modo otimizado, cada classe recebe o limiar que maximizou seu F1 nas 2.957 imagens de validação.",
        )

    m_bundle = bundle["models"][model_key]
    if th_mode == "fixed":
        active_ths = (0.50, 0.50, 0.50, 0.50, 0.50)
    elif th_mode == "opt":
        active_ths = tuple(float(v) for v in m_bundle["opt_thresholds"])
        set_custom_thresholds(list(active_ths))
    else:
        sc = st.columns(5)
        vals = []
        for col, c in zip(sc, CLASSES):
            with col:
                vals.append(
                    float(
                        st.slider(
                            f"Limiar {c}",
                            min_value=0.15,
                            max_value=0.85,
                            step=0.01,
                            key=f"th_{c}",
                        )
                    )
                )
        active_ths = tuple(vals)

    ev = evaluate_configuration(model_key, active_ths, int(grid_k), n_sim=3000)
    grid_lbl = {9: "3×3", 12: "4×3", 16: "4×4"}[int(grid_k)]

    total_imgs = bundle["n_train"] + bundle["n_valid"] + bundle["n_test"]
    st.info(
        f"**Base ReCAPTCHAv2-29k:** {fmt_int(total_imgs)} imagens `100×100` RGB "
        f"({fmt_int(bundle['n_train'])} treino · {fmt_int(bundle['n_valid'])} validação · {fmt_int(bundle['n_test'])} teste) · "
        f"**{fmt_int(bundle['n_params'])} parâmetros** · **{bundle['train_multi_pct']:.1%}** com 2+ rótulos · "
        f"Limiares ativos: `{', '.join(f'{c}={t:.2f}' for c, t in zip(CLASSES, active_ths))}`"
    )

    # Histórico da sessão (colunas fixas!)
    th_tag = {"fixed": "Fixo 0,50", "opt": "Otim. Validação", "custom": "Personalizado"}[th_mode]
    sig = (model_key, int(grid_k), th_mode, tuple(round(t, 2) for t in active_ths))
    if st.session_state.last_sig != sig:
        st.session_state.last_sig = sig
        st.session_state.history.insert(0, {
            "Modelo": MODEL_SHORT[model_key],
            "Limiar": th_tag,
            "Grade": f"{grid_lbl} (k={grid_k})",
            "Por Rótulo": f"{ev['acc_label']:.1%}",
            "Exato (5/5)": f"{ev['acc_exact']:.1%}",
            "Passa Grade": f"{ev['pass_k']:.1%}",
            "F1 car": f"{ev['f1_map']['car']:.3f}",
            "AUC Teste": f"{ev['test_auc']:.3f}",
        })
        st.session_state.history = st.session_state.history[:12]

    # PASSOS 1 e 6 DO TOUR — acima dos 6 KPIs (garante cartões em âmbar visíveis logo abaixo!)
    kpi_focus: set[str] | None = None
    if tour_step == 1:
        kpi_focus = {"lbl", "ex", "pass"}
        render_tour_card(
            step=1,
            badge="👇 Olhe os 3 primeiros blocos em âmbar logo abaixo (CNN Padrão · 3×3)",
            title="O mesmo modelo, três perguntas diferentes, três acurácias diferentes",
            body_html=(
                f"Treinamos a CNN pequena do notebook (<strong>{fmt_int(bundle['n_params'])} parâmetros</strong>, 3 blocos <code>Conv2D + MaxPooling2D</code>) em <strong>{fmt_int(bundle['n_train'])} imagens</strong> e medimos nas <strong>{fmt_int(bundle['n_test'])} imagens de teste</strong>.<br><br>"
                f"Compare os 3 cartões destacados abaixo para a <strong>mesma rede</strong>:<br>"
                f"• <strong>Acerto por Rótulo ({ev['acc_label']:.1%}):</strong> cada resposta sim/não conta isoladamente (5 perguntas por imagem) — parece excelente.<br>"
                f"• <strong>Acerto Exato ({ev['acc_exact']:.1%}):</strong> agora exigimos acertar <em>todos os 5 rótulos juntos</em> na mesma imagem — cai mais de 22 pontos.<br>"
                f"• <strong>Passa na Grade {grid_lbl} ({ev['pass_k']:.1%}):</strong> para passar num desafio de 9 imagens, <strong>todas as 9 respostas</strong> precisam estar certas."
            ),
            concept_html=(
                "<strong>Lição central da Demo 6:</strong> a acurácia média por rótulo esconde o que importa em segurança. "
                "A métrica certa é a <strong>taxa de passagem no desafio completo</strong> — e mesmo caindo para ~52%, um modelo pequeno passar em metade das tentativas já significa que a imagem sozinha não protege."
            ),
        )
    elif tour_step == 6:
        kpi_focus = {"pass", "worst", "best"}
        render_tour_card(
            step=6,
            badge="👇 Voltamos ao topo · Limiares otimizados ativos — veja os KPIs em âmbar e a Seção 1 abaixo",
            title="Exercício 3: um limiar diferente por classe (em vez de 0,50 para todas)",
            body_html=(
                f"No modo padrão usamos corte fixo <code>0,50</code> nas 5 saídas <code>sigmoid</code>. Agora ativamos os <strong>limiares otimizados na validação</strong> "
                f"(<code>{', '.join(f'{c}={t:.2f}' for c, t in zip(CLASSES, active_ths))}</code>):<br>"
                f"• Nos blocos em âmbar abaixo, a taxa de passagem no <code>3×3</code> sobe de <strong>51,7% para {ev['pass_k']:.1%}</strong> (com <code>hydrant</code> chegando a <strong>{ev['per_class_pass']['hydrant']:.1%}</strong> e <code>crosswalk</code> a <strong>{ev['per_class_pass']['crosswalk']:.1%}</strong>).<br>"
                "• Ainda mais crítico no <strong>Exercício 1 (Class Weight)</strong>: lá, recalibrar o limiar de <code>car</code> para <code>0,64</code> recupera quase todo o prejuízo causado pelo corte fixo <code>0,50</code>."
            ),
            concept_html=(
                "<strong>Boa prática sem vazamento:</strong> o limiar por classe é sempre escolhido no conjunto de <strong>validação</strong> (2.957 imagens) e avaliado uma única vez no conjunto de <strong>teste</strong> (2.957 imagens)."
            ),
            mission_html="Experimente trocar o seletor <strong>Limiar de decisão</strong> acima para <strong>Personalizado (5 sliders)</strong> e mexa no limiar de <code>car</code> ou <code>hydrant</code> para ver o efeito instantâneo.",
        )

    render_kpi_grid(ev, int(grid_k), focus_keys=kpi_focus)

    # Banner contextual objetivo
    if model_key == "class_weight" and th_mode == "fixed":
        st.warning(
            f"**Exercício 1 (`class_weight` com limiar fixo `0,50`):** dar peso maior a `car` elevou o Recall de `car` para **95,0%**, "
            f"mas empurrou probabilidades para cima e derrubou a Precision (`58,5%`), fazendo o acerto exato cair para **{ev['acc_exact']:.1%}** e o `{grid_lbl}` para **{ev['pass_k']:.1%}**. "
            "Troque o seletor acima para **Otimizado por classe na validação** para ver o efeito da recalibração de limiar!"
        )
    elif model_key == "data_aug":
        st.success(
            f"**Exercício 2 (*Data Augmentation* — Flip + Rotação ±15°):** endureceu o treino contra decoreba, alcançou a maior **AUC de teste ({ev['test_auc']:.3f})** "
            f"e elevou a taxa de passagem na grade `{grid_lbl}` para **{ev['pass_k']:.1%}** (mas observe a Precision de `crosswalk` na tabela abaixo)."
        )
    elif th_mode == "opt":
        st.success(
            f"**Exercício 3 (Limiares otimizados na validação):** ajustando um limiar por classe nas {fmt_int(bundle['n_valid'])} imagens de validação, "
            f"a CNN passou em **{ev['pass_k']:.1%}** dos desafios `{grid_lbl}` (`hydrant`: **{ev['per_class_pass']['hydrant']:.1%}** vs `car`: **{ev['per_class_pass']['car']:.1%}**)."
        )
    else:
        st.info(
            f"**Leitura direta ({MODEL_SHORT[model_key]} · `{grid_lbl}`):** `{ev['acc_label']:.1%}` por rótulo → `{ev['acc_exact']:.1%}` exato (5/5) → "
            f"**{ev['pass_k']:.1%}** de passagem na grade. Repare na disparidade entre `{ev['best_c']}` (**{ev['per_class_pass'][ev['best_c']]:.1%}**) e `{ev['worst_c']}` (**{ev['per_class_pass'][ev['worst_c']]:.1%}**)."
        )

    # PASSO 2 DO TOUR — acima da Seção 1 (3 acurácias + Passagem por classe + Decaimento k=9/12/16)
    if tour_step == 2:
        render_tour_card(
            step=2,
            badge="👇 Olhe os gráficos de passagem por classe e queda por tamanho da grade abaixo",
            title="Por que a média de 51,7% esconde o risco real? (e Exercício 4: 3×3 vs 4×4)",
            body_html=(
                f"Olhe o gráfico da direita no bloco superior abaixo (<strong>Passagem na grade por classe-alvo</strong>):<br>"
                f"• Quando o desafio pede <code>hydrant</code> (hidrante), a CNN passa em <strong>{ev['per_class_pass']['hydrant']:.1%}</strong> das tentativas (mais de 3 em cada 4)!<br>"
                f"• Quando o desafio pede <code>car</code> (carro), a passagem cai para apenas <strong>{ev['per_class_pass']['car']:.1%}</strong>.<br><br>"
                f"E olhe o gráfico <strong>Exercício 4</strong> logo ao lado: aumentar a grade de <code>3×3 (k=9)</code> para <code>4×3 (k=12)</code> e <code>4×4 (k=16)</code> derruba a taxa de "
                f"<strong>{ev['k_rates'][3]:.1%}</strong> para <strong>{ev['k_rates'][4]:.1%}</strong> e <strong>{ev['k_rates'][5]:.1%}</strong> — mas ainda deixa uma taxa alta demais enquanto cansa o usuário humano."
            ),
            concept_html=(
                "<strong>Regra de projeto de segurança:</strong> um atacante automatizado não precisa acertar 100% de primeira — se passar em 40–50% das vezes (ou >75% em classes fáceis), basta repetir a requisição algumas vezes sem limite de taxa."
            ),
        )

    # Seção 1: 3 métricas + Passagem por classe + Curva Exercício 4 (k=1..16)
    st.subheader("1. Três Perguntas, Três Acurácias & Efeito do Tamanho da Grade (Exercício 4)")
    fig_m = plot_three_metrics_and_classes(ev, int(grid_k))
    st.pyplot(fig_m, use_container_width=True)
    plt.close(fig_m)

    c_dec, c_dtxt = st.columns([1.25, 1.0])
    with c_dec:
        fig_d = plot_grid_decay(ev, int(grid_k))
        st.pyplot(fig_d, use_container_width=True)
        plt.close(fig_d)
    with c_dtxt:
        decay_df = pd.DataFrame({
            "Grade": ["1 imagem (rótulo)", "2×2 (k=4)", "3×2 (k=6)", "3×3 (k=9)", "4×3 (k=12)", "4×4 (k=16)"],
            "Passagem real": [f"{r:.1%}" for r in ev["k_rates"]],
            "Ref. uniforme (acc^k)": [f"{(ev['acc_label'] ** kv):.1%}" for kv in ev["k_values"]],
        })
        st.dataframe(decay_df, hide_index=True, use_container_width=True)
        st.caption(
            "Nota sobre a curva real vs `acc^k`: como `hydrant` e `bicycle` têm erro muito menor que `car`, "
            "a média real das 5 classes cai mais devagar que a curva uniforme `acc^k` — reforçando que classes fáceis dominam a vulnerabilidade."
        )

    # PASSO 3 DO TOUR — acima da Seção 2 (Tabela por classe & Multirrótulo bus x car)
    if tour_step == 3:
        render_tour_card(
            step=3,
            badge="👇 Inspecione a tabela por classe e o bloco de confusão bus × car abaixo",
            title="Multirrótulo: por que `car` (a classe mais frequente) tem o pior desempenho?",
            body_html=(
                f"Ao contrário de bases onde cada foto tem uma única resposta, aqui <strong>{bundle['train_multi_pct']:.1%} das imagens têm 2 ou mais rótulos ao mesmo tempo</strong>.<br><br>"
                f"Olhe a linha <strong><code>car (carro)</code></strong> na tabela abaixo: ela aparece em <strong>37,2%</strong> do treino (quase o dobro das outras), mas tem o menor F1 (<strong>{ev['f1_map']['car']:.3f}</strong>). Por quê?<br>"
                f"• Nas imagens de teste, <strong>{ev['both_bus_car']} cenas contêm <code>bus</code> e <code>car</code> juntos</strong> (carros estacionados ou passando ao fundo de ônibus).<br>"
                f"• Somente nas cenas com ônibus, o modelo comete <strong>{ev['car_err_with_bus']} erros na coluna <code>car</code></strong> — além de ruído, baixa resolução (`100×100`) e carros cortados nas bordas."
            ),
            concept_html=(
                "<strong>Cuidado ao inspecionar dados:</strong> como destacou o notebook, a tabela do cartão original da base no Hugging Face não batia com as contagens reais — por isso sempre medimos a prevalência direto nos dados carregados."
            ),
        )

    # Seção 2: Desempenho por Classe + Análise de Erros Multirrótulo
    st.subheader("2. Desempenho por Classe, Prevalência Real & Erros Multirrótulo")
    st.dataframe(ev["class_df"], hide_index=True, use_container_width=True)
    e1, e2, e3 = st.columns(3)
    with e1:
        st.metric("Imagens com ≥ 1 erro (teste)", f"{fmt_int(ev['total_err_imgs'])} / {fmt_int(bundle['n_test'])}", f"{ev['total_err_imgs']/bundle['n_test']:.1%} do teste")
    with e2:
        st.metric("Cenas com bus + car juntos", fmt_int(ev["both_bus_car"]), "Co-ocorrência no teste")
    with e3:
        st.metric("Erros em car quando bus = 1", fmt_int(ev["car_err_with_bus"]), f"Erros em bus quando car = 1: {fmt_int(ev['bus_err_with_car'])}")

    # PASSOS 4 e 5 DO TOUR — acima da Seção 3 (Curvas de Treino × Validação & Comparação dos 3 modelos)
    if tour_step == 4:
        render_tour_card(
            step=4,
            badge="👇 Preset 2 ativo (Class Weight p/ car) — veja curvas e tabela comparativa abaixo",
            title="Exercício 1: por que `class_weight` aumentou o Recall de `car`, mas derrubou o 3×3?",
            body_html=(
                "Ativamos a CNN treinada com <strong>peso maior na perda para <code>car</code></strong> (Exercício 1). Compare as linhas da tabela <em>Comparação dos 3 Modelos</em> abaixo:<br>"
                "• O <strong>Recall de <code>car</code> saltou de 75,0% para 95,0%</strong> — a rede quase não deixa passar um carro.<br>"
                "• Mas com limiar fixo <code>0,50</code>, a <strong>Precision de <code>car</code> despencou para 58,5%</strong> (a rede passou a marcar carro onde não existe), fazendo o acerto exato cair de <strong>70,3% para 62,3%</strong> e o <code>3×3</code> de <strong>51,7% para 48,4%</strong>."
            ),
            concept_html=(
                "<strong>Princípio prático de ML:</strong> alterar <code>class_weight</code> muda a <em>calibração</em> das probabilidades de saída. "
                "Quando você aumenta o peso de uma classe no treino, <code>0,50</code> deixa de ser o ponto ótimo — é preciso recalibrar o limiar na validação (veremos no Passo 6)."
            ),
        )
    elif tour_step == 5:
        render_tour_card(
            step=5,
            badge="👇 Preset 3 ativo (Data Augmentation) — observe as curvas Treino × Validação abaixo",
            title="Exercício 2: Data Augmentation regulariza o treino — mas faz sentido girar uma faixa?",
            body_html=(
                "Ativamos a CNN treinada com <strong>Data Augmentation</strong> (<code>RandomHorizontalFlip</code> + <code>RandomRotation ±15°</code>).<br>"
                "• Olhe o gráfico da esquerda (<strong>Perda</strong>): como <code>Dropout</code> e <code>Data Augmentation</code> atuam <em>somente no treino</em>, a perda de treino fica mais alta (<strong>0,204</strong> vs 0,184 na CNN padrão — impedindo decoreba), enquanto a validação segue caindo até <strong>0,173</strong>, a <strong>AUC de teste sobe para 0,9654</strong> e a taxa no <code>3×3</code> chega a <strong>52,6%</strong> (e <code>4×4</code> sobe de 43,4% para <strong>45,6%</strong>).<br>"
                "• Porém, olhe na Seção 2 acima o que aconteceu com <code>crosswalk</code> (faixa de pedestres): girar imagens ±15° fez a Precision de <code>crosswalk</code> cair de <strong>94,8% para 89,8%</strong>!"
            ),
            concept_html=(
                "<strong>Regra de Data Augmentation:</strong> espelhamento horizontal faz sentido em cenas de rua (um carro pode ir para esquerda ou direita), mas rotações fortes podem quebrar invariâncias reais do domínio."
            ),
            mission_html="Verificação rápida antes de otimizar os limiares por classe (Passo 6):",
        )
        q5_ans = st.radio(
            "Resposta (Passo 5):",
            options=[
                "Qualquer rotação ou distorção aleatória sempre melhora todas as classes igualmente",
                "Data Augmentation ajuda a generalizar contra overfitting, mas cada transformação precisa respeitar a geometria real das classes",
            ],
            index=None,
            key="tour_q5",
        )
        if q5_ans is not None:
            if q5_ans.startswith("Data Augmentation"):
                st.success("**Correto.** O ganho de generalização depende de transformações realistas; deformar padrões orientados (como faixas de pedestres) pode reduzir a precisão daquela classe. Avance ao **Passo 6**.")
            else:
                st.error("**Incorreto.** Compare `crosswalk` entre a CNN Padrão (`Precision 0,948`) e Data Aug (`Precision 0,898`): transformações que violam a geometria real podem prejudicar classes específicas.")

    # Seção 3: Curvas de Treino × Validação (10 épocas) + Comparação dos 3 Modelos
    st.subheader("3. Curvas de Treino × Validação (10 Épocas) & Comparação dos 3 Modelos (Ex. 1 e 2)")
    fig_hist = plot_training_curves(m_bundle["hist"], MODEL_SHORT[model_key])
    st.pyplot(fig_hist, use_container_width=True)
    plt.close(fig_hist)

    comp_rows = []
    for mk_i in ("baseline", "class_weight", "data_aug"):
        ev_05 = evaluate_configuration(mk_i, (0.50,) * 5, int(grid_k), n_sim=3000, include_decay=False)
        ev_opt = evaluate_configuration(mk_i, tuple(bundle["models"][mk_i]["opt_thresholds"]), int(grid_k), n_sim=3000, include_decay=False)
        h_i = bundle["models"][mk_i]["hist"]
        comp_rows.append({
            "Modelo": MODEL_SHORT[mk_i],
            "Loss final (Tr / Val)": f"{h_i['train_loss'][-1]:.3f} / {h_i['val_loss'][-1]:.3f}",
            "AUC Teste": f"{ev_05['test_auc']:.4f}",
            "F1 car (0,50)": f"{ev_05['f1_map']['car']:.3f}",
            "Exato (0,50)": f"{ev_05['acc_exact']:.1%}",
            f"Grade {grid_lbl} (0,50)": f"{ev_05['pass_k']:.1%}",
            f"Grade {grid_lbl} (Limiar Otim.)": f"{ev_opt['pass_k']:.1%}",
        })
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)

    # PASSO 7 DO TOUR — acima da Seção 4 (Raio-X da CNN)
    if tour_step == 7:
        render_tour_card(
            step=7,
            badge="👇 Interaja com o Raio-X da CNN (filtros, pooling, rotação e Sigmoid × Softmax) abaixo",
            title="Como uma CNN realmente enxerga? Conv2D, ReLU, MaxPooling e Sigmoid vs Softmax",
            body_html=(
                "Na Demo 6, a rede tem 3 blocos <code>Conv2D(3×3, ReLU) + MaxPooling2D(2×2)</code> antes das camadas densas. "
                "No simulador abaixo (construído sobre <strong>cenas geométricas sintéticas</strong>), você enxerga cada etapa:<br>"
                "• <strong>1 → 2 (<code>Conv2D + ReLU</code>):</strong> o filtro 3×3 de bordas horizontais acende forte justamente nas listras da faixa de pedestres.<br>"
                "• <strong>2 → 3 (<code>MaxPooling 2×2</code>):</strong> reduz o mapa pela metade (<code>62×62 → 31×31</code>) preservando os picos mais fortes.<br>"
                "• <strong>Saída <code>Sigmoid</code> vs <code>Softmax</code>:</strong> troque a cena para <em>Ônibus + Carro</em> e veja por que <code>Sigmoid</code> marca os dois juntos (&gt;80%), enquanto <code>Softmax</code> derruba <code>car</code> para 37%!"
            ),
            concept_html=(
                "<strong>Por que a CNN tem 1,37 milhão de parâmetros?</strong> Os 3 blocos convolucionais usam apenas ~93 mil pesos (filtros compartilhados na imagem inteira); mais de <strong>1,28 milhão</strong> de pesos ficam na camada densa <code>Flatten(12.800) → Dense(100)</code>!"
            ),
            mission_html="Teste mudar a <strong>Rotação</strong> para <code>45°</code> e <code>90°</code> na cena <em>Faixa de Pedestres</em> e veja a ativação média do filtro horizontal despencar — é exatamente a intuição do Exercício 2!",
        )

    # Seção 4: Raio-X da CNN (Convolução + ReLU + MaxPooling + Sigmoid vs Softmax)
    st.subheader("4. Raio-X da CNN: Convolução 3×3, ReLU, MaxPooling 2×2 & Sigmoid vs Softmax")
    x1, x2, x3, x4 = st.columns([1.15, 1.35, 0.85, 0.95])
    with x1:
        xray_scene = st.selectbox(
            "Cena geométrica sintética",
            options=["crosswalk", "bus_car", "hydrant"],
            format_func=lambda s: {
                "crosswalk": "Faixa de Pedestres (listras horizontais)",
                "bus_car": "Ônibus + Carro (cena multirrótulo)",
                "hydrant": "Hidrante (estrutura vertical)",
            }[s],
            key="xray_scene",
        )
    with x2:
        xray_kernel = st.selectbox(
            "Filtro Conv2D (kernel 3×3)",
            options=["horiz", "vert", "contour"],
            format_func=lambda k: {
                "horiz": "Bordas horizontais [[-1,-1,-1],[0,0,0],[1,1,1]]",
                "vert": "Bordas verticais [[-1,0,1],[-1,0,1],[-1,0,1]]",
                "contour": "Contorno / Laplaciano (centro +8)",
            }[k],
            key="xray_kernel",
        )
    with x3:
        xray_flip = st.checkbox("RandomFlip (Ex. 2)", key="xray_flip")
    with x4:
        xray_rot = st.select_slider("Rotação (Ex. 2)", options=[0, 15, 30, 45, 90], format_func=lambda d: f"{d}°", key="xray_rot")

    synth_img = make_synthetic_scene(xray_scene, flip_h=bool(xray_flip), rot_deg=int(xray_rot))
    k_mat, k_desc = KERNELS[xray_kernel]
    relu_map, pooled_map = conv2d_relu_maxpool(synth_img, k_mat)

    fig_x = plot_cnn_xray(synth_img, relu_map, pooled_map, k_desc)
    st.pyplot(fig_x, use_container_width=True)
    plt.close(fig_x)

    # Comparação didática Sigmoid (multirrótulo) vs Softmax (multiclasse) — 100% dinâmica pela cena ativa!
    logits_demo = {
        "crosswalk": np.array([-2.2, -2.5, -1.8, 3.1, -2.6]),
        "bus_car": np.array([-2.1, 2.0, 1.5, -2.4, -2.7]),
        "hydrant": np.array([-2.3, -2.6, -2.0, -2.4, 3.4]),
    }[xray_scene]
    sig_p = 1.0 / (1.0 + np.exp(-logits_demo))
    exp_l = np.exp(logits_demo - logits_demo.max())
    soft_p = exp_l / exp_l.sum()

    sig_txt = " · ".join(f"<code>{c}</code>: <strong>{p:.0%}</strong>" for c, p in zip(CLASSES, sig_p))
    soft_txt = " · ".join(f"<code>{c}</code>: <strong>{p:.0%}</strong>" for c, p in zip(CLASSES, soft_p))
    if xray_scene == "bus_car":
        sig_note = f"Soma livre = {sig_p.sum():.0%}. Nesta cena multirrótulo, <code>bus</code> ({sig_p[1]:.0%}) e <code>car</code> ({sig_p[2]:.0%}) passam de 50% juntos."
        soft_note = f"Soma forçada = 100%. <code>car</code> cai abaixo de 50% ({soft_p[2]:.0%}) só porque <code>bus</code> ({soft_p[1]:.0%}) divide os mesmos 100%!"
    else:
        dom_c = "crosswalk" if xray_scene == "crosswalk" else "hydrant"
        sig_note = f"Soma livre = {sig_p.sum():.0%}. Em cena de rótulo único (<code>{dom_c}</code>), Sigmoid ativa apenas a classe presente. Troque para <em>Ônibus + Carro</em> para ver 2 classes juntas!"
        soft_note = f"Soma forçada = 100%. Em rótulo único (<code>{dom_c}</code>), Softmax também funciona — mas troque para <em>Ônibus + Carro</em> para vê-lo derrubar <code>car</code> para 37%!"

    st.markdown(
        '<div class="sig-grid">'
        '<div class="sig-card"><strong>Saída Sigmoid (Multirrótulo — usado na Demo 6):</strong><br>'
        f'{sig_txt}<br><span style="color:#94a3b8;font-size:0.78rem;">{sig_note}</span></div>'
        '<div class="sig-card"><strong>Se usássemos Softmax (Multiclasse — errado aqui):</strong><br>'
        f'{soft_txt}<br><span style="color:#94a3b8;font-size:0.78rem;">{soft_note}</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # PASSO 8 DO TOUR — acima do Exercício 5 e do Histórico (mantém tudo visível abaixo!)
    if tour_step == 8:
        render_tour_card(
            step=8,
            badge="👇 Último passo — Grade 4×4 + Limiar Otimizado ativos · Exercício 5 e Histórico logo abaixo",
            title="Avaliação Defensiva (Ex. 5), Grade 4×4 e Histórico de Experimentos",
            body_html=(
                f"Ativamos o <strong>Cenário 4 (Grade 4×4 · k=16 + Limiares Otimizados)</strong>: mesmo exigindo <strong>16 respostas corretas seguidas</strong>, "
                f"essa CNN simples ainda passa em <strong>{ev['pass_k']:.1%}</strong> das tentativas (com <code>hydrant</code> em <strong>{ev['per_class_pass']['hydrant']:.1%}</strong>).<br><br>"
                "Logo abaixo abrimos a síntese defensiva do <strong>Exercício 5</strong> e o <strong>Histórico de Experimentos</strong> com todas as combinações testadas nesta sessão."
            ),
            concept_html=(
                "<strong>Síntese da Demo 6:</strong> CNNs aprendem atributos visuais direto dos pixels · multirrótulo exige <code>sigmoid</code> + <code>binary_crossentropy</code> · "
                "a métrica de segurança (passar na grade) expõe riscos que a acurácia por rótulo esconde · defesas reais precisam combinar múltiplas camadas além da imagem."
            ),
            mission_html="Clique em <strong>🧠 Abrir Quiz no Guia de Estudo</strong> abaixo para testar os 6 conceitos ou em <strong>✖️ Sair do tour</strong> para exploração livre.",
        )

    # Exercício 5: Discussão Defensiva (abre automaticamente no Passo 8!)
    with st.expander("🛡️ Exercício 5 do Notebook — Avaliação Defensiva: o que fazer quando uma CNN resolve o desafio?", expanded=(tour_step == 8)):
        st.markdown(
            """
            - **Pergunta do notebook (Exercício 5):** *Se um modelo pequeno (1,37 milhão de parâmetros) treinado em minutos resolve mais da metade dos desafios 3×3 (e >77% em hidrantes), o que um defensor pode fazer?*
            - **Análise defensiva em camadas:**
              1. **Não depender apenas do teste visual:** segurança que se apoia numa limitação temporária da IA tem prazo de validade. Grades maiores (`4×4`, `k=16`) reduzem a passagem apenas parcialmente (`~43–46%`), enquanto aumentam muito a fricção para humanos.
              2. **Sinais comportamentais e score de risco (ex.: reCAPTCHA v3 / Turnstile):** analisar trajetória de interação, reputação de IP/ASN, histórico de sessão, impressão de ambiente e atestação criptográfica antes mesmo de exibir um desafio.
              3. **Limitação de taxa (*rate limiting*) e custo progressivo:** impedir que um atacante tente repetidamente até sortear uma grade favorável (como `hydrant`).
              4. **Robustez adversarial (ponte direta para a Demo 9):** pequenas perturbações calculadas na imagem (exemplos adversariais) podem enganar CNNs sem alterar o que o humano vê — tema que exploramos na prática na **Demo 9 (FGSM)**!
            """
        )

    st.subheader("Histórico de Experimentos (sua sessão)")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)

    st.divider()
    st.caption(
        "**Créditos & Uso Responsável:** adaptado do material aberto do **Prof. Dr. Ahirton Lopes** — "
        "[ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) "
        "(MBA em Cyber Security — FIAP, Aula 3). "
        "Referências: Goodfellow et al. (2013, arXiv:1312.6082); base `ReCAPTCHAv2-29k` (`nobodyPerfecZ/recaptchav2-29k`, Hugging Face — sem redistribuição de imagens nem de pesos). "
        "Código desta adaptação interativa em [ztgustavo/demo6-cnn-captcha-lab](https://github.com/ztgustavo/demo6-cnn-captcha-lab) "
        "sob [licença MIT](https://github.com/ztgustavo/demo6-cnn-captcha-lab/blob/main/LICENSE)."
    )

    # Auto-scroll suave somente quando o passo do Tour muda
    if tour_step > 0 and st.session_state.tour_last_scrolled != st.session_state.tour_scroll_nonce:
        st.session_state.tour_last_scrolled = st.session_state.tour_scroll_nonce
        components.html(
            f"""
            <script>
            (function() {{
                var nonce = {int(st.session_state.tour_scroll_nonce)};
                setTimeout(function() {{
                    try {{
                        var el = window.parent.document.getElementById('tour-active-step');
                        if (el) {{
                            el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
                        }}
                    }} catch (e) {{}}
                }}, 120);
            }})();
            </script>
            """,
            height=0,
        )


if __name__ == "__main__":
    render_app()
