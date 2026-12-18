"""Wavelet input sizing, optimizer registration and checkpoint reload."""
import io
import unittest

import torch

from seismic_inversion.models.inversion_model import InverseModel


class WaveletInputSizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_lengths_backward_and_optimizer(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for samples in (126, 138, 950):
                with self.subTest(device=device, samples=samples):
                    torch.manual_seed(42)
                    model = InverseModel(1, 'pinn').to(device)
                    weight = model.wavelet_net[1].weight
                    self.assertTrue(any(weight is p for group in model.optimizer.param_groups
                                        for p in group['params']))
                    x = torch.randn(2, 1, samples, device=device)
                    impedance, (spectrum, _, _) = model(x)
                    self.assertEqual(impedance.shape, x.shape)
                    self.assertEqual(model.wavelet_net[1].in_features,
                                     model.last_shared_representation[0].numel())
                    self.assertTrue(torch.isfinite(spectrum).all())
                    # Exercise the entire wavelet head without depending on final ReLU activity.
                    features = model.last_shared_representation.flatten(1)
                    loss = model.wavelet_net[1](features).square().mean() + impedance.square().mean()
                    loss.backward()
                    self.assertTrue(torch.isfinite(weight.grad).all())
                    self.assertGreater(weight.grad.abs().sum().item(), 0)
                    before = weight.detach().clone()
                    model.optimizer.step()
                    self.assertFalse(torch.equal(before, weight))

    def test_checkpoint_reload(self):
        torch.manual_seed(42)
        for samples in (126, 138, 950):
            with self.subTest(samples=samples):
                source = InverseModel(1, 'pinn').eval()
                x = torch.randn(1, 1, samples)
                with torch.no_grad():
                    expected_ip, expected_wavelet = source(x)
                buffer = io.BytesIO()
                torch.save(source.state_dict(), buffer)
                buffer.seek(0)
                restored = InverseModel(1, 'pinn').eval()
                restored.load_state_dict(torch.load(buffer, weights_only=True))
                with torch.no_grad():
                    actual_ip, actual_wavelet = restored(x)
                torch.testing.assert_close(actual_ip, expected_ip)
                torch.testing.assert_close(actual_wavelet[0], expected_wavelet[0])


if __name__ == '__main__':
    unittest.main()
