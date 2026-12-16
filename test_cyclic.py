"""Finite-record, quantized-WAV regression for the cyclic measurement schedule."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
from scipy.signal import oaconvolve

import mimo_rir as mimo


class CyclicTest(unittest.TestCase):
    def test_exponential_quantized_round_trip(self):
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as tmp:
            for periods in (1, 3):
                out = str(Path(tmp) / f'exponential-{periods}')
                meta = mimo.gen_cyclic_sweeps(out, speakers=4, ir_len=.025, fs=8000,
                                              periods=periods, waveform='exponential')
                self.assertEqual(json.loads(Path(out + '.json').read_text()), meta)
                x, fs = sf.read(out + '.wav', always_2d=True)
                L, N, start = meta['ir_len'], 4 * meta['ir_len'], meta['pre_roll']
                one = x[start:start+N]
                for m in range(4):
                    np.testing.assert_array_equal(one[:, m], np.roll(one[:, 0], m*L))
                for j in range(1, periods):
                    np.testing.assert_array_equal(one, x[start+j*N:start+(j+1)*N])
                np.testing.assert_array_equal(x[start-8:start], one[-8:])
                np.testing.assert_array_equal(x[start+periods*N], one[0])
                mag = abs(np.fft.rfft(one[:, 0]))
                freq = np.fft.rfftfreq(N, 1/fs)
                # Pink power gives 6.02 dB less spectral magnitude at 4x frequency.
                self.assertAlmostEqual(mag[np.argmin(abs(freq-100))] /
                                       mag[np.argmin(abs(freq-400))], 2., places=4)
                self.assertLess(mag.max()/mag.min(), np.sqrt((fs/2)/20)*1.001)
                h = rng.standard_normal((2,4,L))*np.exp(-np.arange(L)/40)
                h[:,:,-1] = .5
                y = np.stack([sum(oaconvolve(x[:,m],h[k,m]) for m in range(4))
                              for k in range(2)],axis=1)
                err=np.linalg.norm(mimo.deconv(meta,y)-h)/np.linalg.norm(h)
                self.assertLess(err,1e-5)
                print(f'exponential cyclic {periods} period(s): relative error {err:.2e}')

    def test_finite_record_round_trip(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as tmp:
            for periods in (1, 3):
                out = str(Path(tmp) / f'cyclic-{periods}')
                meta = mimo.gen_cyclic_sweeps(out, speakers=4, ir_len=0.025,
                                               fs=8000, periods=periods)
                self.assertEqual(json.loads(Path(out + '.json').read_text()), meta)
                x, fs = sf.read(out + '.wav', always_2d=True)
                L, N = meta['ir_len'], 4 * meta['ir_len']
                self.assertEqual(fs, 8000)
                self.assertEqual(x.shape, (mimo.n_samples(meta) + L, 4))
                self.assertTrue(np.all(x[0] == 0))
                self.assertTrue(np.all(x[mimo.n_samples(meta) - 1:] == 0))
                self.assertLessEqual(np.max(np.abs(x)), meta['gain'] + 1.2e-7)
                start = meta['pre_roll']
                one = x[start:start + N]
                spectrum = np.abs(np.fft.rfft(one[:, 0]))
                self.assertLess(np.ptp(spectrum) / spectrum.mean(), 1e-4)
                for m in range(4):
                    np.testing.assert_array_equal(one[:, m], np.roll(one[:, 0], m * L))
                if periods > 1:
                    np.testing.assert_array_equal(x[start:start + N], x[start + N:start + 2 * N])
                # The pre-roll and post-measurement fade continue the SAME cyclic phase.
                np.testing.assert_array_equal(x[start - 8:start], one[-8:])
                np.testing.assert_array_equal(x[start + periods * N], one[0])
                h = rng.standard_normal((2, 4, L)) * np.exp(-np.arange(L) / 40)
                h[:, :, -1] = 0.5  # test full support; do not assume an already settled start
                y = np.stack([sum(oaconvolve(x[:, m], h[k, m]) for m in range(4))
                              for k in range(2)], axis=1)
                recovered = mimo.deconv(meta, y)
                error = np.linalg.norm(recovered - h) / np.linalg.norm(h)
                self.assertLess(error, 1e-5)
                print(f'cyclic {periods} measured period(s): relative error {error:.2e}')
                with self.assertRaisesRegex(ValueError, 'short'):
                    mimo.deconv(meta, y[:start + periods * N - 1])
                with self.assertRaises(FileExistsError):
                    mimo.gen_cyclic_sweeps(out)

    def test_bandpass_round_trip(self):
        """Bandpass on playback only: deconvolution returns h*b, including b's cyclic slot leak."""
        from scipy.signal import butter, sosfilt
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / 'bandpass')
            meta = mimo.gen_cyclic_sweeps(out, speakers=4, ir_len=.025, fs=8000, periods=1,
                                          waveform='exponential', hp=200.)
            self.assertEqual(meta['bandpass'], dict(hp=200., lp=None, order=4))
            self.assertEqual(json.loads(Path(out + '.json').read_text()), meta)
            x, fs = sf.read(out + '.wav', always_2d=True)
            self.assertLessEqual(np.max(np.abs(x)), meta['gain'] + 1.2e-7)
            L, N, start = meta['ir_len'], 4 * meta['ir_len'], meta['pre_roll']
            one = x[start:start + N]
            for m in range(4):
                np.testing.assert_array_equal(one[:, m], np.roll(one[:, 0], m * L))
            np.testing.assert_array_equal(x[start - 8:start], one[-8:])
            # Played spectrum = unfiltered spectrum * |B|: about -48 dB at 50 Hz, flat at 2 kHz.
            sos = butter(4, 200., 'highpass', fs=fs, output='sos')
            ratio = abs(np.fft.rfft(one[:, 0])) / abs(np.fft.rfft(mimo.periodic_sweep(meta)))
            freq = np.fft.rfftfreq(N, 1 / fs)
            r50, r2k = ratio[np.argmin(abs(freq - 50))], ratio[np.argmin(abs(freq - 2000))]
            self.assertLess(r50 / r2k, 10 ** (-40 / 20))
            h = rng.standard_normal((2, 4, L)) * np.exp(-np.arange(L) / 40)
            h[:, :, -1] = .5  # full support: b's tail must wrap into the next slot, as modelled below
            y = np.stack([sum(oaconvolve(x[:, m], h[k, m]) for m in range(4)) for k in range(2)], axis=1)
            hbN = sosfilt(sos, np.pad(h, ((0, 0), (0, 0), (0, 3 * L))))
            target = sum(np.roll(hbN[:, m], m * L, axis=-1) for m in range(4)).reshape(2, 4, L)
            err = np.linalg.norm(mimo.deconv(meta, y) - target) / np.linalg.norm(target)
            self.assertLess(err, 1e-5)
            print(f'exponential cyclic + 200 Hz highpass: relative error {err:.2e}')

    def test_bandpass_bad_arguments_do_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / 'invalid')
            for kwargs in [dict(hp=0.), dict(hp=4000.), dict(lp=float('nan')),
                           dict(hp=1000., lp=500.), dict(hp=100., bp_order=0)]:
                with self.assertRaises(ValueError):
                    mimo.gen_cyclic_sweeps(out, speakers=4, ir_len=.025, fs=8000, **kwargs)
            self.assertFalse(Path(out + '.wav').exists())
            meta = dict(method='noise', fs=8000, speakers=2, ir_len=100, gain=.5, dur=8000, seed=0,
                        bandpass=dict(hp=100., lp=None, order=4))
            with self.assertRaisesRegex(ValueError, 'noise'):
                mimo.gen(meta, out)

    def test_bad_arguments_do_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / 'invalid')
            for kwargs in [dict(speakers=0), dict(periods=0), dict(fs=0), dict(periods=1.5),
                           dict(gain=0), dict(gain=2), dict(ir_len=float('nan')),
                           dict(ir_len=1e-10), dict(waveform='invalid'),
                           dict(waveform='exponential',f1=0),
                           dict(waveform='exponential',f1=24000),
                           dict(waveform='exponential',f1=float('nan'))]:
                with self.assertRaises(ValueError):
                    mimo.gen_cyclic_sweeps(out, **kwargs)
            self.assertFalse(Path(out + '.wav').exists())


if __name__ == '__main__':
    unittest.main()
