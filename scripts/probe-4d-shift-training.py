"""Training/validation-only hypotheses audit; never opens a shift reference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.engine import load_model, move, evaluate
from seismic_inversion.fourd.losses import supervised_terms, physics_terms
from seismic_inversion.fourd.physics import vp_seismic, tau_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    training = Path(args.training)
    best, saved = load_model(training/'best.ckpt', device)
    data = PairedData(saved['config'], normalization=saved['normalization'])
    report = dict(device=device, reference_shift_used=False, checkpoints={})
    for filename in ('best.ckpt', 'last.ckpt'):
        model, saved = load_model(training/filename, device)
        result = dict(epoch=saved['epoch'])
        for split in ('train', 'val'):
            pred, truth, shifts = [], [], []
            with torch.no_grad():
                wavelet = model.estimate_wavelet()
                for batch in DataLoader(data.dataset(split), batch_size=4):
                    batch = move(batch, device)
                    out = model(batch['input'], wavelet)
                    mask = batch['vp_mask'].all(dim=1)
                    q = torch.log(out['vp'][:, 1]/out['vp'][:, 0])
                    labels = batch['vp']
                    target = torch.log(labels[:, 1][mask]/labels[:, 0][mask])
                    pred.extend(q[mask].cpu().tolist())
                    truth.extend(target.cpu().tolist())
                    shifts.extend(out['time_shift_interval_ms'][:, 0][mask].cpu().tolist())
            p, y, h = map(np.array, (pred, truth, shifts))
            result[split] = dict(n=len(p), q_mae=float(abs(p-y).mean()), q_rmse=float(np.mean((p-y)**2)**.5),
                q_pcc=float(np.corrcoef(p, y)[0, 1]), q_prediction_range=[float(p.min()), float(p.max())],
                q_label_range=[float(y.min()), float(y.max())], q_label_mean=float(y.mean()),
                q_label_std=float(y.std()), q_zero_baseline_mae=float(abs(y).mean()),
                shift_range_ms=[float(h.min()), float(h.max())])
        report['checkpoints'][filename] = result
    batch = move(next(iter(DataLoader(data.dataset('train'), batch_size=4))), device)
    best.train()  # cuDNN GRU backward requires a training-mode forward; no dropout/batch stats here.
    wavelet = best.estimate_wavelet()
    out = best(batch['input'], wavelet)
    terms = supervised_terms(out, batch, data.normalization['vp_scales'], 'mae')
    physical, _, _ = physics_terms(out, batch, best.dt_ms, data.normalization['seismic_std'],
        difference_scale=data.normalization['seismic_difference_scale'])
    terms.update(physical)
    qscale = report['checkpoints']['best.ckpt']['train']['q_label_std']
    mask = batch['vp_mask'].all(dim=1)
    q_pred = torch.log(out['vp'][:, 1]/out['vp'][:, 0])[mask]
    q_label = torch.log(batch['vp'][:, 1][mask]/batch['vp'][:, 0][mask])
    terms['candidate_paired_q'] = ((q_pred-q_label)/max(qscale, .005)).abs().mean()
    groups = {'vp_head': list(best.vp_head.parameters()), 'shift_head': list(best.shift_head.parameters()),
              'encoder_cnn': list(best.cnn.parameters())}
    report['gradient_norms'] = {}
    for name, term in terms.items():
        record = {'loss': term.item()}
        for group, parameters in groups.items():
            grads = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
            record[group] = float(sum(g.square().sum().item() for g in grads if g is not None)**.5)
        report['gradient_norms'][name] = record
    # Exact null direction of the implemented amplitude operator, not an optimizer claim.
    v = 2600+torch.arange(25, dtype=torch.float64)[None,None,:]*10
    vp = torch.cat((v, v*1.03), dim=1)
    w = torch.tensor([[[.2, 1., -.4]]], dtype=torch.float64)
    scaled = vp.clone(); scaled[:,1] *= 1.1
    s0 = vp_seismic(vp, w)[1]; s1 = vp_seismic(scaled, w)[1]
    interval = 2*(scaled[:, :1]/scaled[:, 1:]-1)
    report['null_direction'] = dict(monitor_rescale_factor=1.1,
        max_seismic_change=float((s0-s1).abs().max()),
        max_tau_residual=float(tau_residual(scaled, interval, 2)[2].abs().max()),
        q_change=float(np.log(1.1)))
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
