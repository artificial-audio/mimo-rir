"""MIMO RIR measurement prototype: excitation generation and deconvolution.

M loudspeakers play one multichannel WAV (from Reaper), K microphones are recorded
sample-synchronously on the same interface. Methods:

  ess      exponential sweeps, one loudspeaker at a time (non-simultaneous reference)
  perfect  one periodic perfect sweep, circularly shifted by m*L for loudspeaker m
  cyclic   same cyclic waveform; short warm-up, one measured period by default
  noise    independent Gaussian white noise per loudspeaker, cross-correlation

  python mimo_rir.py gen perfect -o perfect          -> perfect.wav (play) + perfect.json (keep)
  python mimo_rir.py deconv perfect.json rec.wav     -> rec_ir.npy, shape [mics, speakers, L]
  python mimo_rir.py test

deconv regenerates the excitation from the .json, so the big WAV is never read back.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, sosfilt, sosfreqz


def ess(n, fs, f1=20.0, fade=0.01):
    """Exponential sine sweep f1 -> fs/2 over n samples, raised-cosine fades."""
    T, R = n / fs, np.log(fs / 2 / f1)
    x = np.sin(2 * np.pi * f1 * T / R * (np.exp(np.arange(n) / fs * R / T) - 1))
    w = np.hanning(2 * int(fade * fs))
    x[: len(w) // 2] *= w[: len(w) // 2]
    x[-(len(w) // 2):] *= w[len(w) // 2:]
    return x


def perfect_sweep(N):
    """Periodic linear sweep with exactly flat spectrum: circular autocorrelation is a delta."""
    k = np.arange(N // 2 + 1)
    x = irfft(np.exp(-2j * np.pi * k**2 / N), N)
    return x / np.abs(x).max()


def periodic_sweep(meta):
    """Base period; exponential variant has pink power above f1 and a nonzero LF shelf."""
    N = meta['speakers'] * meta['ir_len']
    if meta.get('waveform', 'linear') == 'linear':
        return perfect_sweep(N)
    if meta['waveform'] != 'exponential':
        raise ValueError('waveform must be linear or exponential')
    fs, f1 = meta['fs'], meta['f1']
    if not np.isfinite(f1) or not 0 < f1 < fs / 2:
        raise ValueError('f1 must be between zero and Nyquist')
    f = np.fft.rfftfreq(N, 1 / fs)
    # Integrating t(f)=T*log(f/f1)/log(Nyquist/f1) gives exponential group delay.
    integral = f * np.log(np.maximum(f, fs / N) / f1) - f + f1
    phase = -2 * np.pi * (N / fs) / np.log(fs / 2 / f1) * integral
    X = np.exp(1j * phase) / np.sqrt(np.maximum(f, f1))
    # Continue the phase below f1 to avoid concentrating the LF shelf into a large pulse.
    X[0] = np.copysign(abs(X[0]), X[0].real)
    # A real Nyquist bin preserves its magnitude; phase is rounded to 0 or pi.
    if N % 2 == 0:
        X[-1] = np.copysign(abs(X[-1]), X[-1].real)
    x = irfft(X, N)
    return x / np.abs(x).max()


def check_bandpass(meta):
    bp = meta.get('bandpass')
    if not bp:
        return
    if meta['method'] == 'noise':
        raise ValueError('bandpass is not supported for noise')
    hp, lp, nyq = bp.get('hp'), bp.get('lp'), meta['fs'] / 2
    if hp is None and lp is None:
        raise ValueError('bandpass needs hp and/or lp')
    for f in (hp, lp):
        if f is not None and not (np.isfinite(f) and 0 < f < nyq):
            raise ValueError('bandpass edges must be between zero and Nyquist')
    if hp is not None and lp is not None and not hp < lp:
        raise ValueError('bandpass needs hp < lp')
    if not (isinstance(bp.get('order'), (int, np.integer)) and bp['order'] > 0):
        raise ValueError('bandpass order must be a positive integer')


def bandpass(meta, x, circular):
    """(played, reference): x through the playback bandpass, and x unfiltered, same scale.

    Deconvolving against the reference yields h*b: the bandpass becomes part of the RIR,
    while the inverse stays as well-conditioned as the unfiltered sweep's. Causal Butterworth
    only: linear-phase pre-ringing would wrap into the previous loudspeaker's cyclic slot.
    """
    bp = meta.get('bandpass')
    if not bp:
        return x, x
    fs, order = meta['fs'], bp['order']
    sos = np.vstack([butter(order, f, kind, fs=fs, output='sos')
                     for f, kind in ((bp.get('hp'), 'highpass'), (bp.get('lp'), 'lowpass')) if f is not None])
    if circular:  # periodic steady state is exactly the frequency response at the FFT bins
        _, H = sosfreqz(sos, np.fft.rfftfreq(len(x), 1 / fs), fs=fs)
        y = irfft(rfft(x) * H, len(x))
    else:
        y = sosfilt(sos, x)
    c = np.abs(y).max()  # keep the played peak at gain; the reference shares the scale
    return y / c, x / c


def ess_slot(meta):
    """(played, reference) for one ESS slot of sweep_len + ir_len samples; filter tail runs into the gap."""
    s = np.pad(ess(meta['sweep_len'], meta['fs'], meta['f1']), (0, meta['ir_len']))
    return bandpass(meta, s, circular=False)


def n_samples(meta):
    """Excitation length; the WAV adds ir_len samples of silence after it."""
    M, L = meta['speakers'], meta['ir_len']
    if meta['method'] == 'ess':
        return M * (meta['sweep_len'] + L)
    if meta['method'] == 'cyclic':
        return meta['pre_roll'] + meta['periods'] * M * L + meta['fade']
    return meta['periods'] * M * L if meta['method'] == 'perfect' else meta['dur']


def excite(meta, a, b):
    """Excitation samples [a, b) for all loudspeakers, shape [b-a, M]. Deterministic from meta."""
    M, L, fs = meta['speakers'], meta['ir_len'], meta['fs']
    t = np.arange(a, b)
    if meta['method'] == 'ess':
        s = ess_slot(meta)[0]  # sweep + ir_len gap (zeros unless a bandpass tail rings into it)
        slot, i = t // len(s), t % len(s)
        on = slot < M
        x = np.zeros((b - a, M))
        x[on.nonzero()[0], slot[on]] = s[i[on]]
    elif meta['method'] in ('perfect', 'cyclic'):
        phase = t - meta.get('pre_roll', 0)
        played = bandpass(meta, periodic_sweep(meta), circular=True)[0]
        x = played[(phase[:, None] - L * np.arange(M)) % (M * L)]
        if meta['method'] == 'cyclic':
            fade = meta['fade']
            ramp_in = np.clip(t / (fade - 1), 0, 1)
            ramp_out = np.clip((n_samples(meta) - 1 - t) / (fade - 1), 0, 1)
            x *= ((1 - np.cos(np.pi * ramp_in)) * (1 - np.cos(np.pi * ramp_out)) / 4)[:, None]
    else:  # noise: one RNG stream per 1 s block, so any range can be regenerated
        c0, c1 = a // fs, -(-b // fs)
        x = np.concatenate([np.random.default_rng([meta['seed'], c]).standard_normal((fs, M)) for c in range(c0, c1)])
        x = np.clip(x[a - c0 * fs: b - c0 * fs] / 4, -1, 1)
    return meta['gain'] * x


def gen(meta, out):
    check_bandpass(meta)
    n, fs = n_samples(meta), meta['fs']
    # RF64: 128 channels pass the 4 GB WAV limit within a few minutes
    with sf.SoundFile(out + '.wav', 'w', fs, meta['speakers'], 'PCM_24', format='RF64') as f:
        for a in range(0, n, fs):
            f.write(excite(meta, a, min(a + fs, n)))
        f.write(np.zeros((meta['ir_len'], meta['speakers'])))
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(f"{out}.wav: {(n + meta['ir_len']) / fs:.1f} s, {meta['speakers']} ch")


def gen_cyclic_sweeps(out, *, speakers=128, ir_len=0.75, fs=48000, gain=0.5, periods=1,
                      waveform='linear', f1=20.0, hp=None, lp=None, bp_order=4):
    """Write shifted cyclic sweeps + JSON. ir_len is RIR support/spacing in seconds.

    hp/lp (Hz) add a causal Butterworth bandpass to the played signal only; it ends up in h.

    All speakers play simultaneously. One measured period lasts speakers*ir_len;
    a 10 ms fade-in plus one RIR-length warm-up establishes the periodic state.
    Fades occur only outside the measured periods; internal wraps stay unchanged.
    """
    if not all(isinstance(v, (int, np.integer)) and v > 0 for v in (speakers, fs, periods)):
        raise ValueError('speakers, fs and periods must be positive integers')
    if not np.isfinite(ir_len) or ir_len <= 0 or not np.isfinite(gain) or not 0 < gain <= 1:
        raise ValueError('ir_len must be positive and finite; gain must be in (0, 1]')
    if waveform not in ('linear', 'exponential'):
        raise ValueError('waveform must be linear or exponential')
    if waveform == 'exponential' and (not np.isfinite(f1) or not 0 < f1 < fs / 2):
        raise ValueError('f1 must be between zero and Nyquist')
    L = 2 * round(ir_len * fs / 2)
    if L < 2:
        raise ValueError('ir_len must span at least two samples')
    out = str(out)
    if any(Path(out + ext).exists() for ext in ('.wav', '.json')):
        raise FileExistsError(f'{out}.wav or .json already exists; choose a new output name')
    fade = max(2, round(0.01 * fs))
    meta = dict(method='cyclic', fs=fs, speakers=speakers, ir_len=L, gain=gain,
                periods=periods, pre_roll=L + fade, fade=fade)
    if waveform == 'exponential':
        meta.update(waveform=waveform, f1=f1)
    if hp is not None or lp is not None:
        meta.update(bandpass=dict(hp=hp, lp=lp, order=bp_order))
    gen(meta, out)
    print(f"All {speakers} speakers simultaneous; spacing {L/fs:.6g} s; "
          f"{periods} measured period(s) of {speakers*L/fs:.6g} s; "
          f"warm-up {meta['pre_roll']/fs:.6g} s; no period discarded.")
    return meta


def deconv(meta, y):
    """y: recording [n, mics], sample 0 = excitation start. Returns h [mics, M, L]."""
    M, L, fs, g = meta['speakers'], meta['ir_len'], meta['fs'], meta['gain']
    if meta['method'] == 'cyclic':
        required = meta['pre_roll'] + meta['periods'] * M * L
        if len(y) < required:
            raise ValueError(f'cyclic recording is short: {len(y)} samples; need {required}')
    y = np.pad(y, ((0, max(0, n_samples(meta) + L - len(y))), (0, 0)))
    if meta['method'] == 'ess':
        ref = ess_slot(meta)[1]  # unfiltered sweep: a bandpass stays in h instead of being inverted
        S, nfft = len(ref), next_fast_len(2 * len(ref) - L)
        X = rfft(ref, nfft)
        # ponytail: fixed Tikhonov inverse; band-limit to [f1, fs/2] if the out-of-band noise bothers
        inv = X.conj() / (np.abs(X) ** 2 + 1e-8 * np.abs(X).max() ** 2)
        h = np.stack([irfft(rfft(y[m * S:(m + 1) * S], nfft, axis=0) * inv[:, None], nfft, axis=0)[:L] for m in range(M)])
        return h.transpose(2, 0, 1) / g
    if meta['method'] in ('perfect', 'cyclic'):
        N, P = M * L, meta['periods']
        if meta['method'] == 'cyclic':
            start = meta['pre_roll']
            Y = y[start:start + P * N].reshape(P, N, -1).mean(0)
        else:
            Y = y[N:P * N].reshape(P - 1, N, -1).mean(0)  # legacy: discard first period
        ref = bandpass(meta, periodic_sweep(meta), circular=True)[1]
        d = irfft(rfft(Y, axis=0) / rfft(ref)[:, None], N, axis=0)
        return d.reshape(M, L, -1).transpose(2, 0, 1) / g  # tails longer than L leak into speaker m+1
    # noise: block-wise cross-correlation, normalised by each channel's energy
    C, n = fs, meta['dur']
    nfft = next_fast_len(C + L)
    R, E = 0, 0
    for a in range(0, n, C):
        x = excite(meta, a, min(a + C, n))
        R = R + rfft(x, nfft, axis=0).conj()[:, :, None] * rfft(y[a:a + C + L], nfft, axis=0)[:, None, :]
        E = E + (x ** 2).sum(0)
    return (irfft(R, nfft, axis=0)[:L] / E[:, None]).transpose(2, 1, 0)


def test():
    """Simulate a random MIMO system and check that each method recovers it."""
    from scipy.signal import oaconvolve
    rng = np.random.default_rng(0)
    fs, M, K, L = 8000, 4, 2, 200
    h = rng.standard_normal((K, M, L)) * np.exp(-np.arange(L) / 40)
    bp = dict(bandpass=dict(hp=300.0, lp=3000.0, order=4))
    sos = np.vstack([butter(4, 300.0, 'highpass', fs=fs, output='sos'), butter(4, 3000.0, 'lowpass', fs=fs, output='sos')])
    hb = sosfilt(sos, h)  # bandpass on playback -> deconvolution returns h*b
    # perfect: the tail of h*b beyond L wraps into the next loudspeaker's slot; model it exactly
    hbN = sosfilt(sos, np.pad(h, ((0, 0), (0, 0), (0, (M - 1) * L))))
    hb_cyc = sum(np.roll(hbN[:, m], m * L, axis=-1) for m in range(M)).reshape(K, M, L)
    for extra, target, tol in [(dict(method='ess', sweep_len=fs, f1=20.0), h, 0.05),
                               (dict(method='perfect', periods=3), h, 1e-6),
                               (dict(method='noise', dur=30 * fs, seed=1), h, 0.15),
                               (dict(method='ess', sweep_len=fs, f1=20.0, **bp), hb, 0.05),
                               (dict(method='perfect', periods=3, **bp), hb_cyc, 1e-6)]:
        meta = dict(fs=fs, speakers=M, ir_len=L, gain=0.5, **extra)
        check_bandpass(meta)
        n = n_samples(meta)
        x = excite(meta, 0, n)
        assert np.abs(x).max() <= meta['gain'] + 1e-12
        y = np.stack([sum(oaconvolve(x[:, m], h[k, m])[:n + L] for m in range(M)) for k in range(K)], 1)
        err = np.linalg.norm(deconv(meta, y) - target) / np.linalg.norm(target)
        print(f"{meta['method']:8s}{' +bandpass' if 'bandpass' in meta else '          '} rel. error {err:.2e}")
        assert err < tol, meta['method']
    print('ok')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gen')
    g.add_argument('method', choices=['ess', 'perfect', 'noise', 'cyclic'])
    g.add_argument('-o', '--out', required=True)
    g.add_argument('--fs', type=int, default=48000)
    g.add_argument('--speakers', type=int, default=128)
    g.add_argument('--ir-len', type=float, default=None, help='RIR support/spacing in s; default 0.75 for cyclic, 0.25 otherwise')
    g.add_argument('--gain', type=float, default=0.5)
    g.add_argument('--sweep-len', type=float, default=2.0, help='s (ess)')
    g.add_argument('--f1', type=float, default=20.0, help='Hz (ess or exponential cyclic)')
    g.add_argument('--waveform', choices=['linear', 'exponential'], default='linear', help='cyclic sweep shape')
    g.add_argument('--periods', type=int, default=None, help='cyclic: measured periods (default 1); perfect: total periods (default 4, first discarded)')
    g.add_argument('--dur', type=float, default=60.0, help='s (noise)')
    g.add_argument('--seed', type=int, default=0, help='noise')
    g.add_argument('--hp', type=float, default=None, help='Hz, highpass on playback only; stays in the measured RIR')
    g.add_argument('--lp', type=float, default=None, help='Hz, lowpass on playback only; stays in the measured RIR')
    g.add_argument('--bp-order', type=int, default=4, help='Butterworth order per edge')
    d = sub.add_parser('deconv')
    d.add_argument('meta')
    d.add_argument('rec', help='recorded WAV, mics only')
    d.add_argument('--latency', type=int, default=0, help='samples to drop from the recording start (measure via loopback)')
    d.add_argument('-o', '--out')
    sub.add_parser('test')
    a = p.parse_args()
    if a.cmd == 'test':
        test()
    elif a.cmd == 'gen':
        if a.method == 'cyclic':
            gen_cyclic_sweeps(a.out, speakers=a.speakers, ir_len=a.ir_len if a.ir_len is not None else 0.75,
                              fs=a.fs, gain=a.gain, periods=a.periods if a.periods is not None else 1,
                              waveform=a.waveform, f1=a.f1, hp=a.hp, lp=a.lp, bp_order=a.bp_order)
            p.exit()
        if a.waveform != 'linear':
            p.error('--waveform exponential requires gen cyclic')
        ir_len = a.ir_len if a.ir_len is not None else 0.25
        meta = dict(method=a.method, fs=a.fs, speakers=a.speakers, ir_len=2 * round(ir_len * a.fs / 2), gain=a.gain)
        meta |= {'ess': dict(sweep_len=round(a.sweep_len * a.fs), f1=a.f1),
                 'perfect': dict(periods=a.periods if a.periods is not None else 4),
                 'noise': dict(dur=round(a.dur * a.fs), seed=a.seed)}[a.method]
        if a.hp is not None or a.lp is not None:
            meta['bandpass'] = dict(hp=a.hp, lp=a.lp, order=a.bp_order)
        gen(meta, a.out)
    else:
        meta = json.load(open(a.meta))
        y, fs = sf.read(a.rec, always_2d=True)
        assert fs == meta['fs'], f'recording at {fs} Hz, excitation at {meta["fs"]} Hz'
        h = deconv(meta, y[a.latency:])
        out = a.out or a.rec.rsplit('.', 1)[0] + '_ir.npy'
        np.save(out, h)
        print(f'{out}: {h.shape} [mics, speakers, samples]')
