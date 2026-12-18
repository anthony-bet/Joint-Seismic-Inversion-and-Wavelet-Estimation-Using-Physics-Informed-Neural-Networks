import torch
from torch import nn, optim

def gaussian_kernel1d(kernel_size: int, sigma: float,
                      out_channels: int,
                      in_channels: int,
                      device: str = "cuda") -> torch.Tensor:

    assert kernel_size % 2 == 1, "Kernel size must be odd"

    # 1. Generate 1D Gaussian (size = kernel_size)
    x = torch.arange(kernel_size, dtype=torch.float, device=device) - kernel_size // 2
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()  # normalize

    # 2. Expand to (out_channels, in_channels, kernel_size)
    kernel = kernel.view(1, 1, -1).expand(out_channels, in_channels, -1)

    return kernel


class _XavierLazyLinear(nn.LazyLinear):
    """Infer flattened feature size on first use, preserving Xavier initialization."""

    def reset_parameters(self):
        super().reset_parameters()
        if not self.has_uninitialized_params() and self.in_features > 0:
            nn.init.xavier_uniform_(self.weight)


class InverseModel(nn.Module):
    """Infer the wavelet head's input size from the first batch or checkpoint.

    Each PINN instance then expects that same feature shape.
    """

    def __init__(self, in_channels, model, wavelet_output = 10, nonlinearity="tanh"):
        super(InverseModel, self).__init__()
        self.in_channels = in_channels
        self.activation =  nn.ReLU() if nonlinearity=="relu" else nn.Tanh()
        self.phase = nn.Parameter(torch.tensor(1, dtype=torch.float), requires_grad=True)
        self.kerel_sigma = nn.Parameter(torch.tensor(1, dtype=torch.float), requires_grad=True)
        
        self.model = model

        self.wavelet_output = wavelet_output

        self.cnn1 = nn.Sequential(nn.Conv1d(in_channels=self.in_channels,
                                           out_channels=8,
                                           kernel_size=5,
                                           padding=2,
                                           dilation=1),
                                  nn.GroupNorm(num_groups=self.in_channels,
                                               num_channels=8))

        self.cnn2 = nn.Sequential(nn.Conv1d(in_channels=self.in_channels,
                                           out_channels=8,
                                           kernel_size=5,
                                           padding=6,
                                           dilation=3),
                                  nn.GroupNorm(num_groups=self.in_channels,
                                               num_channels=8))

        self.cnn3 = nn.Sequential(nn.Conv1d(in_channels=self.in_channels,
                                           out_channels=8,
                                           kernel_size=5,
                                           padding=12,
                                           dilation=6),
                                  nn.GroupNorm(num_groups=self.in_channels,
                                               num_channels=8))

        self.cnn = nn.Sequential(self.activation,
                                 nn.Conv1d(in_channels=24,
                                           out_channels=16,
                                           kernel_size=3,
                                           padding=1),
                                 nn.GroupNorm(num_groups=self.in_channels,
                                              num_channels=16),
                                 self.activation,

                                 nn.Conv1d(in_channels=16,
                                           out_channels=16,
                                           kernel_size=3,
                                           padding=1),
                                 nn.GroupNorm(num_groups=self.in_channels,
                                              num_channels=16),
                                 self.activation,

                                 nn.Conv1d(in_channels=16,
                                           out_channels=16,
                                           kernel_size=1),
                                 nn.GroupNorm(num_groups=self.in_channels,
                                              num_channels=16),
                                 self.activation)

        self.gru = nn.GRU(input_size=self.in_channels,
                          hidden_size=8,
                          num_layers=3,
                          batch_first=True,
                          bidirectional=True)

        self.cnn_out = nn.Sequential(self.activation,
                                     nn.Conv1d(in_channels=16,
                                               out_channels=8,
                                               kernel_size=5,
                                               padding=2),
                                    nn.GroupNorm(num_groups=self.in_channels,
                                                 num_channels=8),

                                    self.activation,
                                    nn.Conv1d(in_channels=8,
                                               out_channels=8,
                                               kernel_size=3,
                                               padding=1),
                                    nn.GroupNorm(num_groups=self.in_channels,
                                                 num_channels=8),

                                    self.activation,
                                    nn.Conv1d(in_channels=8,
                                               out_channels=8,
                                               kernel_size=1,
                                               padding=0),
                                    nn.GroupNorm(num_groups=self.in_channels,
                                                 num_channels=8),
                                    self.activation)
                                    
        self.gru_out = nn.GRU(input_size=8,
                              hidden_size=8,
                              num_layers=1,
                              batch_first=True,
                              bidirectional=True)
        self.out = nn.Linear(in_features=16, out_features=self.in_channels)

        if self.model=='pinn':
            self.wavelet_net = nn.Sequential(
                                        nn.Flatten(),
                                        # Infer channels * samples from the shared representation.
                                        _XavierLazyLinear(out_features=500),
                                        nn.ReLU(),
                                        nn.Dropout(p=0.3),
                                        nn.Linear(in_features=500,out_features=100),
                                        nn.ReLU(),
                                        nn.Dropout(p=0.3),
                                        nn.Linear(in_features=100,out_features=self.wavelet_output),
                                        nn.ReLU(),)
        self.optimizer = optim.Adam(self.parameters(), 3e-4, weight_decay=1e-4)

        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.ConvTranspose1d):
                nn.init.xavier_uniform_(m.weight.data)
                m.bias.data.zero_()
            elif isinstance(m, nn.GroupNorm):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear) and not isinstance(m, nn.LazyLinear):
                nn.init.xavier_uniform_(m.weight.data)

    def forward(self, x):
        cnn_out1 = self.cnn1(x)
        cnn_out2 = self.cnn2(x)
        cnn_out3 = self.cnn3(x)
        cnn_out = self.cnn(torch.cat((cnn_out1,cnn_out2,cnn_out3),dim=1))

        tmp_x = x.transpose(-1, -2)
        rnn_out, _ = self.gru(tmp_x)
        rnn_out = rnn_out.transpose(-1, -2)

        x = rnn_out + cnn_out
        self.last_shared_representation = x
    
        # impedance inversion head
        x_ = self.cnn_out(x)
        tmp_x = x_.transpose(-1, -2)
        x_, _ = self.gru_out(tmp_x)
        x_ = self.out(x_)
        x_ = x_.transpose(-1,-2)

        if self.model=='pinn':
            # wavelet spectrum head
            wavelet = self.wavelet_net(x)
            wavelet = wavelet.unsqueeze(1)
            kernel_size = 5
            kernel = gaussian_kernel1d(kernel_size,self.kerel_sigma,
                                    wavelet.shape[1],wavelet.shape[1],
                                        wavelet.device)

            wavelet = torch.conv1d(wavelet, kernel, padding='same')

            w_shape = wavelet.shape
            wavelet = wavelet.mean(dim=0).expand(w_shape)

            return x_, [wavelet, self.phase, self.kerel_sigma]
        elif self.model=='nn':
            return x_, [None, None, None]

