import streamlit as st
import numpy as np
from PIL import Image
from scipy import ndimage, signal
from skimage import img_as_float
from skimage.metrics import mean_squared_error, structural_similarity

RESIZE_DIM = 300
DOWNSCALING_FACT = 4

PASSBAND_FRACTION = 0.90
STOPBAND_FRACTION = 1.10

def calc_metrics(references, output, label: str) -> dict:
    return {
        'label': label,
        'mse': np.mean([mean_squared_error(reference, output) for reference in references]),
        'ssim': np.mean([
            structural_similarity(reference, output, data_range=1.0, channel_axis=-1)
            for reference in references
        ])
    }

def format_metrics_table(metrics_1, *args):
    metrics = {}
    for key,value in metrics_1.items():
        data = [metrics_1[key]]
        for arg in args:
            data.append(arg[key])
        metrics[key] = data
    return metrics       

def box_kernel(D):
    K = max(1, int(round(D)))
    return np.ones(K) / K

def gauss_kernel(D, s=None):
    s = s or D / 2                      
    m = np.arange(-int(np.ceil(3*s)), int(np.ceil(3*s)) + 1)
    h = np.exp(-m**2 / (2*s**2))
    return h / h.sum()    

def lpf_kernel(D):
    # 1D Hamming-windowed sinc, cutoff wc = pi / D.
    K = 2 * int(np.ceil(2 * D)) + 1
    M0 = (K - 1) // 2                        # center
    n = np.arange(K)
    h_ideal = (1 / D) * np.sinc((n - M0) / D)
    h = np.hamming(K) * h_ideal              # window W[n]
    return h / h.sum()                       # DC gain = 1

def alias_metrics(kernel, D, n_freqs=16384):
    if D <= 1:
        raise ValueError("D must be greater than 1 when measuring aliasing")

    frequencies, response = signal.freqz(kernel, worN=n_freqs, fs=1.0)
    gain = np.abs(response)
    cutoff = 0.5 / D
    # Do not score the finite-width transition band as passband or stopband.
    passband = frequencies <= PASSBAND_FRACTION * cutoff
    stopband = frequencies >= STOPBAND_FRACTION * cutoff
    epsilon = np.finfo(float).tiny

    passband_ripple_db = 20 * np.log10(
        max(gain[passband].max(), epsilon) /
        max(gain[passband].min(), epsilon)
    )
    peak_stopband_db = 20 * np.log10(max(gain[stopband].max(), epsilon))
    stopband_energy = np.trapezoid(gain[stopband] ** 2, frequencies[stopband])

    return {
        "cutoff": cutoff,
        "passband_ripple_db": passband_ripple_db,
        "peak_stopband_db": peak_stopband_db,
        "stopband_energy": stopband_energy,
    }

# Available anti-aliasing filters
FILTERS = {
    "Windowed-Sinc (Hamming)": lpf_kernel,
    "Gaussian": gauss_kernel,
    "Box (Moving Average)": box_kernel,
}

def resize__(image, target_shape, filter=False, kernel_fn=lpf_kernel):
    H, W = image.shape[:2]
    th, tw = target_shape
    Dy, Dx = H / th, W / tw                  # sampling factors

    # 1. LPF (separable: rows, then columns), only if downsampling
    if filter:
        if Dy > 1:
            image = ndimage.convolve1d(image, kernel_fn(Dy), axis=0, mode="reflect")
        if Dx > 1:
            image = ndimage.convolve1d(image, kernel_fn(Dx), axis=1, mode="reflect")

    # 2. decimation
    out = np.zeros((th, tw, 3))
    for i in range(th):
        for j in range(tw):
            out[i, j] = image[int(i * Dy), int(j * Dx)]

    return np.clip(out, 0, 1)                # keep values on 0-1 range


st.set_page_config(page_title="Filter Demo", page_icon="🖼️")

st.markdown("# Filter Demo")
st.sidebar.header("Filter Demo")

filter_name = st.selectbox("Anti-aliasing filter", list(FILTERS))
uploaded_img = st.file_uploader("Please Upload an Image", key="img")

frequency_metrics = alias_metrics(FILTERS[filter_name](DOWNSCALING_FACT), DOWNSCALING_FACT)
st.subheader("Anti-aliasing characteristics")
metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("Passband ripple", f"{frequency_metrics['passband_ripple_db']:.2f} dB")
metric_col2.metric("Peak stopband", f"{frequency_metrics['peak_stopband_db']:.2f} dB")
metric_col3.metric("Stopband energy", f"{frequency_metrics['stopband_energy']:.4f}")

if uploaded_img is not None:
    uploaded_img.seek(0)  # rewind so the same file re-reads on rerun
    img = Image.open(uploaded_img).convert("RGB")
    st.image(img, caption="Image")

    signal = img_as_float(np.array(img))
    
    target_shape = (signal.shape[0] // DOWNSCALING_FACT, signal.shape[1] // DOWNSCALING_FACT)

    signal_aa = resize__(signal, target_shape, filter=True, kernel_fn=FILTERS[filter_name])
    signal_no_aa = resize__(signal, target_shape)
    references = [
        img_as_float(np.array(img.resize(target_shape[::-1], Image.LANCZOS))),
        img_as_float(np.array(img.resize(target_shape[::-1], Image.BICUBIC))),
    ]


    col1, col2 = st.columns(2)

    with col1:
        st.header("Anti-Aliasing ON")
        #st.caption(filter_name)
        st.image(signal_aa)

    with col2:
        st.header("Anti-Aliasing OFF")
        st.image(signal_no_aa)

    metrics = calc_metrics(references, signal_aa, "With AA")
    no_aa_metrics = calc_metrics(references, signal_no_aa, "No AA")
    total_metrics = format_metrics_table(metrics, no_aa_metrics)
    st.table(total_metrics)
    st.caption("MSE and SSIM are averaged across Lanczos and bicubic reference downsampling.")
