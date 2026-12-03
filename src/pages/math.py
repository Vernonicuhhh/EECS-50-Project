import streamlit as st

st.set_page_config(page_title="Filter Math", page_icon="📈")

st.markdown("# Filter Math")
st.sidebar.header("Filter Math")

st.markdown(
    r"""
    ## Low-pass filtering and downsampling

    Let the original image be the pixel array $x[m,n]$, where
    $m \in [0,M-1]$ and $n \in [0,N-1]$. Before reducing its resolution,
    we pass it through a low-pass filter to remove detail that cannot be
    represented at the lower sampling rate.
    """
)

st.latex(r"""
    v[m,n] = x[m,n] * h[m,n]
""")

st.markdown(
    r"""
    Here, $v[m,n]$ is the filtered image (it has the same dimensions as the
    original), $h[m,n]$ is the impulse response of the RC low-pass filter,
    and $*$ denotes two-dimensional convolution:
    """
)

st.latex(r"""
    \begin{aligned}
    v[m,n]
        &= \sum_{k=-\infty}^{\infty}\sum_{\ell=-\infty}^{\infty}
           x[k,\ell] \, h[m-k,n-\ell].
    \end{aligned}
""")

st.markdown(
    r"""
    For an image, samples outside its finite bounds are handled according to
    the chosen boundary rule (for example, zero padding or edge replication).
    The filter can be applied independently along the height and width when
    its response is separable:
    """
)

st.latex(r"""
    h[m,n] = h_{1\mathrm{D}}[m] \, h_{1\mathrm{D}}[n].
""")

st.markdown(
    """
    We normalize the one-dimensional filter for unit DC gain, so a constant
    image keeps the same average brightness after filtering:
    """
)

st.latex(r"""
    \widetilde{h}_{1\mathrm{D}}[n]
        = \frac{h_{1\mathrm{D}}[n]}
               {\displaystyle\sum_k h_{1\mathrm{D}}[k]},
    \qquad
    \sum_n \widetilde{h}_{1\mathrm{D}}[n] = 1.
""")

st.markdown("## Downsampling")
st.markdown(
    r"""
    Downsampling by an integer factor $D$ keeps every $D^\text{th}$ pixel in
    each direction. Let $y[p,q]$ be the final, smaller image. Setting
    $m = Dp$ and $n = Dq$ gives
    """
)

st.latex(r"""
    \boxed{
        y[p,q] = v[Dp,Dq]
              = v[m,n]
    }
""")

st.markdown(
    r"""
    Thus filtering is performed first to suppress frequencies that would
    alias, and then every $D^\text{th}$ filtered pixel is retained. For an
    $M \times N$ input, the output is approximately
    $\lceil M/D \rceil \times \lceil N/D \rceil$.
    """
)
