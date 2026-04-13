from torch.nn.functional import conv1d
import torch


def batch_convolve_same_multichannel(rc: torch.Tensor,
                                     w: torch.Tensor) -> torch.Tensor:
    """
    Per-sample, per-channel 1D convolution with SAME length.

    rc: (B, C, L)  - input signals
    w:  (B, C, K)  - kernels (one per sample, per channel)
    return: (B, C, L)
    """
    B, C, L = rc.shape
    Bw, Cw, K = w.shape
    assert Bw == B and Cw == C, "rc and w must have same (B, C)"
    assert K % 2 == 1, "For 'same' length, kernel_size K should be odd"

    # SAME padding for odd kernel
    pad = (K - 1) // 2

    # We want B*C independent convolutions:
    #   each input channel (rc[b, c]) with its own kernel (w[b, c])
    # Trick: reshape to use groups = B*C

    # (B, C, L) -> (1, B*C, L)
    rc_ = rc.reshape(1, B * C, L)

    # (B, C, K) -> (B*C, 1, K)
    w_ = w.reshape(B * C, 1, K)

    # Grouped conv: groups = B*C  → B*C independent convs
    out = conv1d(rc_, w_, padding=pad, groups=B * C)  # (1, B*C, L)

    # Back to (B, C, L)
    out = out.reshape(B, C, L)
    return out





class ConvolutionalForwardModel:

    def __init__(self, dt_s, duration_s, n_chanels, wavelet_lenght):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.dt = dt_s
        self.duration = duration_s

        N=wavelet_lenght
        if N % 2 == 0:
            N += 1  # Make even
        self.N = N

        self.wavelet_model = torch.ones((n_chanels,n_chanels,N), device=self.device)



    def generate_wavelet(self, envelope, phase):

        freqs = torch.fft.rfftfreq(self.N, d=self.dt, device=self.device)
        
        spectrum = envelope * torch.exp(1j * phase)

        # Inverse FFT to get wavelet
        wavelet = torch.fft.irfft(spectrum, n=self.N, norm='forward')
        wavelet = torch.real(wavelet)
        
        wavelet = torch.fft.fftshift(wavelet, dim=2)
        # wavelet = torch.fft.fftshift(wavelet, dim=0)

        final_wavelet = self.wavelet_model*wavelet

        t = torch.linspace(-self.duration/2, self.duration/2, self.N)

        return t, final_wavelet, freqs
    


    def forward(self, ip, wavelet):

        x_d = ip[..., 1:] - ip[..., :-1]
        x_a = (ip[..., 1:] + ip[..., :-1])

        rc = x_d / x_a


        synth = batch_convolve_same_multichannel(rc, wavelet)

        return rc, synth


if __name__=='__main__':
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    import numpy as np

    dt = torch.tensor(4e-3, dtype=torch.float32)
    duration = torch.tensor(0.2, dtype=torch.float32)
    phase = torch.tensor(0, dtype=torch.float32)
    
    N = int(duration / dt)
    if N % 2 == 0:
        N += 1  # Make odd
    
    N_freq = N // 2 + 1
    
    envelope = torch.zeros((1,1,N_freq), dtype=torch.float32)
    envelope[:,:,1:8] = 1

    impedance = torch.ones((1,1,300))
    for i in range(0, 300, 10):
        impedance[0,0,i:] = np.random.uniform(1,2)


    # impedance[0,0,:] += torch.cos(torch.linspace(0,5,300)*5+2)

    if torch.cuda.is_available():
        envelope = envelope.cuda()
        dt = dt.cuda()
        duration = duration.cuda()
        phase =  phase.cuda()
        impedance = impedance.cuda()

    w = ConvolutionalForwardModel(dt,duration,1,N)

    time, wavelet, freqs = w.generate_wavelet(envelope, phase)

    rc, synthetic_seismic = w.forward(impedance, wavelet)



    time = time.cpu()
    wavelet = wavelet.cpu()
    freqs = freqs.cpu()
    envelope = envelope.cpu()
    synthetic_seismic = synthetic_seismic.cpu()
    rc = rc.cpu()
    impedance = impedance.cpu()


    envelope = envelope[0,0,:].reshape(-1,1)
    wavelet = wavelet[0,0,:].reshape(-1,1)  
    synthetic_seismic = synthetic_seismic[0,0,:].reshape(-1,1)  
    rc = rc[0,0,:].reshape(-1,1)  
    impedance = impedance[0,0,:].reshape(-1,1)  

    # Create figure
    fig = plt.figure(figsize=(10, 5))
    
    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(4, 1,
                  left=0.07, right=0.95,
                  bottom=0.07, top=0.95,
                  wspace=0.2, hspace=0.2)
    
    # Main axis (easy to expand: just add more subplots from gs)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[3, 0])
    # Example plot
    ax1.plot(time, wavelet)
    ax2.plot(freqs, envelope)
    ax3.plot(synthetic_seismic/synthetic_seismic.max(), label='synthetic')
    ax3.plot(rc/rc.max(), label='RC')
    ax4.plot(impedance, label='impedance')
    ax3.legend()
    ax4.legend()
    
    plt.show()