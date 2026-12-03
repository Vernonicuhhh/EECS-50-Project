import streamlit as st
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import data, img_as_float, transform
from skimage.transform import resize
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity,
    normalized_root_mse
)

RESIZE_DIM = 300
DOWNSCALING_FACT = 4

def calc_metrics(orig, new, label:str) -> dict:
    return {
        'label': label,
        'mse': mean_squared_error(orig, new),
        'nrmse': normalized_root_mse(orig,new),
        'psnr': peak_signal_noise_ratio(orig, new, data_range=1.0),
        'ssim': structural_similarity(orig, new, data_range=1.0, channel_axis=-1)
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
    # 1D windowed-sinc low-pass, cutoff wc = pi/D
    K = 2 * int(np.ceil(2 * D)) + 1          # odd length, grows with D
    M0 = (K - 1) // 2                        # center
    n = np.arange(K)
    h_ideal = (1 / D) * np.sinc((n - M0) / D)
    h = np.hamming(K) * h_ideal              # window W[n]
    return h / h.sum()                       # DC gain = 1

# Available anti-aliasing filters: name -> kernel(D) returning a 1D kernel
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

if uploaded_img is not None:
    uploaded_img.seek(0)  # rewind so the same file re-reads on rerun
    img = Image.open(uploaded_img)
    st.image(img, caption="Image")

    img = img.convert("RGB") 
    signal = img_as_float(np.array(img))
    
    target_shape = (signal.shape[0] // DOWNSCALING_FACT, signal.shape[1] // DOWNSCALING_FACT)

    signal_aa = resize__(signal, target_shape, filter=True, kernel_fn=FILTERS[filter_name])
    signal_no_aa = resize__(signal, target_shape)

    img_aa = transform.resize(
        signal_aa, signal.shape, anti_aliasing=False
    )
    img_no_aa = transform.resize(
        signal_no_aa, signal.shape, anti_aliasing=False
    )


    col1, col2 = st.columns(2)

    with col1:
        st.header("Anti-Aliasing ON")
        #st.caption(filter_name)
        st.image(signal_aa)

    with col2:
        st.header("Anti-Aliasing OFF")
        st.image(signal_no_aa)

    metrics = calc_metrics(signal, img_aa, "With AA")
    no_aa_metrics = calc_metrics(signal, img_no_aa, "No AA")
    total_metrics = format_metrics_table(metrics, no_aa_metrics)
    st.table(total_metrics)




