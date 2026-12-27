import torch
import torch.nn.functional as F


def parallel_complex_scan(a_re, a_im, u_re, u_im):
    
    B, L, D = a_re.shape
    dtype = a_re.dtype

    # 1. P[t] = cumprod(a[t]) in polar form
    r = torch.sqrt(a_re * a_re + a_im * a_im + 1e-12)     # magnitude
    theta = torch.atan2(a_im.float(), a_re.float())        # argument (fp32)

    R = torch.cumprod(r, dim=1)                            # cumulative magnitude (fp32, may underflow to ~1e-14)
    Theta = torch.cumsum(theta, dim=1)                     # cumulative angle

    P_re = R * torch.cos(Theta).to(dtype)
    P_im = R * torch.sin(Theta).to(dtype)

    # 2. v[t] = u[t] / P[t] (elementwise complex division)
    mag2 = P_re * P_re + P_im * P_im
    mag2 = mag2.clamp(min=1e-16)                            # guards div-by-zero only when P=0
    v_re = (u_re * P_re + u_im * P_im) / mag2              # Re(u * conj(P) / |P|²)
    v_im = (u_im * P_re - u_re * P_im) / mag2              # Im(u * conj(P) / |P|²)

    # 3. V[t] = cumsum(v)[t]
    V_re = torch.cumsum(v_re, dim=1)
    V_im = torch.cumsum(v_im, dim=1)

    # 4. h[t] = P[t] * V[t] (elementwise complex multiply)
    h_re = P_re * V_re - P_im * V_im
    h_im = P_re * V_im + P_im * V_re

    return h_re, h_im
