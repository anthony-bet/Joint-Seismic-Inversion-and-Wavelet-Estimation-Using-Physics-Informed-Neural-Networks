"""Export shared-pair predictions on baseline geometry, TWT ms, IEEE float32.

Samples outside the product's validity mask are zero; companion masks distinguish
these placeholders from a physical zero. Source SEG-Y and NumPy arrays are read-only.
"""
import json
import os
from pathlib import Path
import numpy as np
import segyio
import yaml
from .shifts import cumulative_time_shift, shift_metadata


def export_prediction_segy(prediction, output=None):
    prediction = Path(prediction)
    output = Path(output) if output is not None else prediction/'segy'
    if output.exists():
        raise FileExistsError(f'SEG-Y output already exists: {output}')
    meta = json.loads((prediction/'metadata.json').read_text(encoding='utf-8'))
    if not meta.get('complete'):
        raise ValueError('Inference arrays are not complete')
    checkpoint = Path(meta['checkpoint'])
    config = yaml.safe_load((checkpoint.parent/'config.yaml').read_text(encoding='utf-8'))
    if not config['data'].get('pair'):
        raise ValueError('SEG-Y export requires the shared-pair viewer export in data.pair')
    pair = Path(config['data']['pair'])
    geometry = json.loads((pair/'pair.json').read_text(encoding='utf-8'))
    if not geometry.get('complete') or geometry.get('layout') != 'shared_pair':
        raise ValueError('Require complete shared-pair geometry')
    source_path = Path(geometry['sources']['baseline']['path'])
    time_ms = np.load(prediction/'time_ms.npy', allow_pickle=False)
    if time_ms.ndim != 1 or len(time_ms) < 2 or not np.isfinite(time_ms).all():
        raise ValueError('Invalid TWT axis')
    dt_ms = float(time_ms[1]-time_ms[0])
    if dt_ms <= 0 or not np.allclose(np.diff(time_ms), dt_ms, rtol=0, atol=1e-6):
        raise ValueError('SEG-Y requires uniform positive sampling')
    dt_us = int(round(dt_ms*1000))
    delay_ms = int(round(time_ms[0]))
    if not np.isclose(dt_us, dt_ms*1000, rtol=0, atol=1e-6) or not 1 <= dt_us <= 65535:
        raise ValueError('Sampling is not representable as integer microseconds')
    if not np.isclose(delay_ms, time_ms[0], rtol=0, atol=1e-6) or not -32768 <= delay_ms <= 32767 or len(time_ms) > 65535:
        raise ValueError('TWT origin/sample count not representable in SEG-Y rev1 headers')
    ids = np.load(prediction/'source_trace_indices.npy', allow_pickle=False)
    pair_ids = np.load(pair/'source_trace_indices.npy', mmap_mode='r', allow_pickle=False)
    xy = np.load(prediction/'xy.npy', allow_pickle=False)
    if (ids.ndim != 1 or len(ids) == 0 or not np.issubdtype(ids.dtype, np.integer)
            or pair_ids.shape != (len(ids), 2) or not np.array_equal(ids, pair_ids[:, 0])):
        raise ValueError('Prediction traces do not match baseline source IDs')
    n, t = len(ids), len(time_ms)
    if xy.shape != (n, 2) or not np.array_equal(xy, np.load(pair/'xy.npy')) or not np.array_equal(time_ms, np.load(pair/'time_ms.npy')):
        raise ValueError('Prediction XY/time grid differs from its viewer export')
    roi = np.load(pair/'seismic_mask.npy', mmap_mode='r', allow_pickle=False)
    valid = np.load(prediction/'seismic_valid_mask.npy', mmap_mode='r', allow_pickle=False)
    if roi.shape != (n, 1, t) or valid.shape != (n, 2, t):
        raise ValueError('Invalid export masks')
    arrays = {}
    for name in ('vp_base', 'vp_monitor', 'delta_vp', 'time_shift_interval_ms',
                 'seismic_base_estimated', 'seismic_monitor_estimated'):
        array = np.load(prediction/f'{name}.npy', mmap_mode='r', allow_pickle=False)
        if array.shape != (n, 1, t):
            raise ValueError(f'{name} must be [N,1,T]')
        arrays[name] = array
    shift_datum = float(meta.get('time_shift', {}).get('datum_ms',
        config.get('inference', {}).get('time_shift_datum_ms', 0.)))
    native = meta.get('flow') == 'native_registration_v2'
    shift_info = shift_metadata(shift_datum, anchored_context=native)
    if (prediction/'time_shift_ms.npy').exists():
        arrays['time_shift_ms'] = np.load(prediction/'time_shift_ms.npy', mmap_mode='r', allow_pickle=False)
        if arrays['time_shift_ms'].shape != (n, 1, t):
            raise ValueError('time_shift_ms must be [N,1,T]')
    shift_info['cumulative_source'] = ('time_shift_ms.npy, verified against interval integration'
        if 'time_shift_ms' in arrays else 'computed during export from time_shift_interval_ms.npy')
    definitions = {
        'vp_base': ('m/s', 'roi'), 'vp_monitor': ('m/s', 'roi'), 'delta_vp': ('m/s', 'roi'),
        'time_shift_ms': ('ms; cumulative event shift; datum at ROI segment top', 'roi'),
        'seismic_base_estimated': ('source amplitude', 'seismic'),
        'seismic_monitor_estimated': ('source amplitude', 'seismic'),
        'seismic_difference_estimated': ('source amplitude; monitor minus base', 'seismic'),
        'inversion_valid_mask': ('1 valid, 0 outside', 'roi'),
        'seismic_valid_mask': ('1 valid, 0 outside', 'seismic')}
    if native:
        aligned_valid = np.load(prediction/'aligned_seismic_valid_mask.npy', mmap_mode='r', allow_pickle=False)
        shift_valid = np.load(prediction/'time_shift_valid_mask.npy', mmap_mode='r', allow_pickle=False)
        arrays['seismic_monitor_aligned_to_base'] = np.load(prediction/'seismic_monitor_aligned_to_base.npy', mmap_mode='r', allow_pickle=False)
        if any(value.shape != (n, 1, t) for value in (aligned_valid, shift_valid, arrays['seismic_monitor_aligned_to_base'])):
            raise ValueError('Invalid native alignment/shift arrays')
        if not shift_valid.all():
            raise ValueError('Native shift integration requires continuous full context')
        definitions.update(time_shift_ms=('ms; cumulative shift; S[0]=0 at unchanged upper context', 'shift'),
            seismic_base_estimated=('source amplitude', 'base_seismic'),
            seismic_monitor_estimated=('source amplitude', 'monitor_seismic'),
            seismic_monitor_aligned_to_base=('source amplitude; monitor sampled on baseline time', 'aligned'),
            aligned_seismic_valid_mask=('1 valid, 0 outside', 'aligned'),
            time_shift_valid_mask=('1 valid, 0 outside', 'shift'),
            seismic_base_valid_mask=('1 valid, 0 outside', 'base_seismic'),
            seismic_monitor_valid_mask=('1 valid, 0 outside', 'monitor_seismic'))
        if meta.get('boundary', {}).get('mode') == 'zero_padding':
            # Predictions cover the original viewer window. Keep a distinct ROI
            # product so full output support is never confused with supervision.
            for name in ('vp_base', 'vp_monitor', 'delta_vp', 'inversion_valid_mask', 'seismic_difference_estimated', 'seismic_valid_mask'):
                definitions[name] = (definitions[name][0], 'window')
            definitions['inversion_roi_mask'] = ('1 inside horizon ROI, 0 outside', 'roi')

    def samples(name, start, stop):
        mask = np.asarray(roi[start:stop, 0], dtype=bool)
        if definitions[name][1] == 'seismic':
            mask = mask & np.asarray(valid[start:stop]).all(axis=1)
        if native:
            category = definitions[name][1]
            if category == 'window':
                mask = np.asarray(shift_valid[start:stop, 0], dtype=bool)
            if category == 'shift':
                mask = np.asarray(shift_valid[start:stop, 0], dtype=bool)
            elif category == 'aligned':
                mask = np.asarray(aligned_valid[start:stop, 0], dtype=bool)
            elif category in ('base_seismic', 'monitor_seismic'):
                mask = np.asarray(valid[start:stop, int(category == 'monitor_seismic')], dtype=bool)
        if name.endswith('valid_mask') or name == 'inversion_roi_mask':
            return mask.astype(np.float32)
        if name == 'time_shift_ms':
            integrated = cumulative_time_shift(arrays['time_shift_interval_ms'][start:stop, 0], mask, shift_datum).astype(np.float32)
            if name in arrays:
                values = arrays[name][start:stop, 0]
                if not np.array_equal(values[mask], integrated[mask]):
                    raise ValueError('Saved cumulative time shift does not match interval integration/datum')
            else:
                values = integrated
        elif name == 'seismic_difference_estimated':
            values = arrays['seismic_monitor_estimated'][start:stop, 0]-arrays['seismic_base_estimated'][start:stop, 0]
        else:
            values = arrays[name][start:stop, 0]
        if not np.isfinite(values[mask]).all():
            raise ValueError(f'Nonfinite valid samples in {name}')
        return np.where(mask, values, 0).astype(np.float32)

    xbyte, ybyte = geometry['xy_header_bytes']
    manifest = dict(complete=False, checkpoint=str(checkpoint), source_segy=str(source_path),
        trace_count=n, samples=t, dt_ms=dt_ms, start_twt_ms=float(time_ms[0]),
        time_convention='TWT', format='SEG-Y rev1, big endian IEEE float32 (code 5)',
        trace_order='baseline viewer order; baseline source headers mapped by source_trace_indices',
        invalid_samples='zero placeholders; use companion masks',
        shift=shift_info, boundary=meta.get('boundary', {'mode': 'valid'}),
        products={name: dict(unit=unit, validity=mask, file=f'{name}.sgy')
                  for name, (unit, mask) in definitions.items()})
    if native:
        for name, product in manifest['products'].items():
            product['time_coordinate'] = ('native_monitor' if name in ('seismic_monitor_estimated', 'seismic_monitor_valid_mask')
                else 'common_acquisition_TWT' if name in ('seismic_difference_estimated', 'seismic_valid_mask') else 'baseline')
    with segyio.open(str(source_path), 'r', ignore_geometry=True) as source:
        if (ids < 0).any() or (ids >= source.tracecount).any() or len(np.unique(ids)) != n:
            raise ValueError('Invalid baseline header mapping')
        scalar = source.attributes(segyio.TraceField.SourceGroupScalar)[:][ids].astype(float)
        factor = np.where(scalar < 0, 1/np.maximum(abs(scalar), 1), np.where(scalar == 0, 1, scalar))
        source_xy = np.column_stack([source.attributes(byte)[:][ids]*factor for byte in (xbyte, ybyte)])
        if not np.allclose(source_xy, xy, rtol=0, atol=1e-4):
            raise ValueError('Source SEG-Y headers do not reproduce the prediction XY')
        output.mkdir(parents=True, exist_ok=False)

        def save_manifest():
            temporary_manifest = output/'manifest.tmp'
            temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            os.replace(temporary_manifest, output/'manifest.json')

        save_manifest()
        try:
            for name, (unit, _) in definitions.items():
                print(f'Exporting SEG-Y: {name} ({n} traces, {t} samples)', flush=True)
                spec = segyio.spec()
                spec.tracecount, spec.format, spec.samples = n, 5, time_ms
                temporary = output/f'{name}.partial.sgy'
                with segyio.create(str(temporary), spec) as target:
                    target.text[0] = segyio.tools.create_text_header({
                        1: '4D PINN ESTIMATED PRODUCT; BASELINE GEOMETRY',
                        2: 'PRODUCT: '+name.upper(), 3: 'SAMPLE UNIT: '+unit.upper(),
                        4: f'TWT AXIS MS; DT={dt_ms:g} MS; START={time_ms[0]:g} MS',
                        5: 'IEEE FLOAT32; INVALID SAMPLES ZERO; SEE COMPANION MASKS',
                        6: ('SHIFT: CUMULATIVE MS; S[0]=0 AT UNCHANGED UPPER CONTEXT' if native else
                            f'SHIFT: CUMULATIVE MS; S={shift_datum:g} AT EACH VALID ROI SEGMENT TOP'),
                        7: 'CHECKPOINT: '+checkpoint.name, 8: 'SEE MANIFEST.JSON FOR UNITS, MASKS AND PROVENANCE'})
                    target.bin = source.bin
                    for field, value in ((segyio.BinField.Format, 5), (segyio.BinField.Samples, t),
                        (segyio.BinField.SamplesOriginal, t), (segyio.BinField.Interval, dt_us),
                        (segyio.BinField.IntervalOriginal, dt_us), (segyio.BinField.ExtendedHeaders, 0),
                        (segyio.BinField.SEGYRevision, 256), (segyio.BinField.TraceFlag, 1)):
                        target.bin[field] = value
                    for start in range(0, n, 256):
                        stop = min(start+256, n)
                        values = samples(name, start, stop)
                        for offset, index in enumerate(range(start, stop)):
                            target.header[index] = source.header[int(ids[index])]
                            for field, value in ((segyio.TraceField.TRACE_SEQUENCE_LINE, index+1),
                                (segyio.TraceField.TRACE_SEQUENCE_FILE, index+1),
                                (segyio.TraceField.DelayRecordingTime, delay_ms),
                                (segyio.TraceField.TRACE_SAMPLE_COUNT, t),
                                (segyio.TraceField.TRACE_SAMPLE_INTERVAL, dt_us),
                                (segyio.TraceField.TraceValueMeasurementUnit, 0),
                                (segyio.TraceField.TraceWeightingFactor, 0)):
                                target.header[index][field] = value
                            target.trace[index] = values[offset]
                # Read back every sample before publishing the individual file.
                with segyio.open(str(temporary), 'r', ignore_geometry=True) as check:
                    if (check.tracecount != n or check.bin[segyio.BinField.Format] != 5
                            or not np.allclose(check.samples, time_ms, rtol=0, atol=1e-6)):
                        raise ValueError(f'Invalid SEG-Y grid/format in {name}')
                    for start in range(0, n, 256):
                        stop = min(start+256, n)
                        if not np.array_equal(check.trace.raw[start:stop], samples(name, start, stop)):
                            raise ValueError(f'SEG-Y readback mismatch in {name}')
                    for field in (xbyte, ybyte, segyio.TraceField.SourceGroupScalar,
                                  segyio.TraceField.INLINE_3D, segyio.TraceField.CROSSLINE_3D):
                        if not np.array_equal(check.attributes(field)[:], source.attributes(field)[:][ids]):
                            raise ValueError(f'SEG-Y geometry mismatch in {name}')
                os.replace(temporary, output/f'{name}.sgy')
                manifest['products'][name]['verified'] = True
                save_manifest()
            manifest['complete'] = True
            save_manifest()
        except Exception as exc:
            manifest['error'] = f'{type(exc).__name__}: {exc}'
            save_manifest()
            raise
    return output
