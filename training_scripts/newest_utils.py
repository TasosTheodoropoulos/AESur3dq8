from pycbc import conversions
import h5py
import numpy as np
from joblib import Parallel, delayed
import sxs
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

import os
from newest_models import myoverlap

# Dataset locations. Override with environment variables to run elsewhere.
# --- Paper (8192-sample) datasets, used by ae_train / full_model_train / fine_tuning ---
# NRHybSur3dq8 (125k waveforms, dt=0.5M, 8192 samples) and SXS (2,2) at 8192 samples.
LEGACY_HM_DATASET = os.environ.get(
    "AESUR_NRHYBSUR_PATH",
    "/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/DANSur_22/data/NRHybSur3dq8_hm_dataset.hdf",
)
SXS_HM_PATH = os.environ.get(
    "AESUR_SXS_PATH",
    "/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/sxs/sxs_waves_allmodes_8192.h5",
)
# --- Legacy 2048-sample datasets, used only by the optuna scripts ---
approximant_path = os.environ.get(
    "AESUR_NRHYBSUR_2048_PATH", '/almacen/tasos/datasets/NRHybSur3dq8_dataset.hdf'
)
SXS_path = os.environ.get("AESUR_SXS_2048_PATH", '/almacen/tasos/datasets/sxs_waveforms.h5')

# Mode index mapping: index in the HDF5 Waveforms array -> (l, m) tuple
MODE_MAP = {0: (2, 2), 1: (3, 3), 2: (2, 1), 3: (4, 4)}
MODE_MAP_INV = {v: k for k, v in MODE_MAP.items()}
# %%
def get_approximant_data():
    """
    Load the approximant data from the specified file.
    """
    global waves_app, params_app, param_keys
    # Load the approximant data from the file
    with h5py.File(approximant_path, 'r') as f:
        # wavs = [()] #2000:3400
        wavs = np.roll(f['Waveforms'][:1000000], -0, axis=-1)[...,-2048:]
        # wavs = np.fft.fft(wavs)
        params = f['Parameters'][:1000000]
        # ds = np.array([wavs, params])
        param_keys = f['Parameters'].attrs['names']
        [waves_app, params_app] = wavs, params
    return waves_app, params_app, param_keys


def _get_NR_data(group, key):
    if key == 'waveform':
        out = group['waveform']['(2,2)'][:] if 'waveform' in group.keys() else group['Lev1/waveform'][:]
        # if (out.shape[-1]) <2048:
        #     print(out.shape)
        #     out = np.pad(out, ( 2048-len(out), 0), 'constant', constant_values=(0, 0))
        # mass = 100
        out = out[-2048:]
    elif key == 'metadata':
        metagroup = 'metadata'# if 'metadata' in group.keys() else 'Lev1/metadata'
        q = group[f'{metagroup}/mass_ratio'][()]
        #print(q)
        s1z = group[f'{metagroup}/dimensionless_spin1'][2][()]
        s2z = group[f'{metagroup}/dimensionless_spin2'][2][()]
        s1y = group[f'{metagroup}/dimensionless_spin1'][1][()]
        s1x = group[f'{metagroup}/dimensionless_spin1'][0][()]
        s2y = group[f'{metagroup}/dimensionless_spin2'][1][()]
        s2x= group[f'{metagroup}/dimensionless_spin2'][0][()]
        ecc = group[f'{metagroup}/eccentricity'][()]
        m2 = 100*q/(1+q)
        m1 = 100-m2
        chi_p = (conversions.chi_p(m1,m2, s1x,s1y,s2x,s2y))
        out = np.array([q,s1z,s2z,chi_p,ecc])
        #filt =  np.abs(group[f'{metagroup}/eccentricity'][()])<1e-2
        #print(out)
    else:
        out = None
    return out
def get_sxs_data():
    """
    Load the SXS data from the specified file.
    """
    global waves_sxs, params_sxs, names_sxs
    # Load the SXS data from the file
    with h5py.File(SXS_path, 'r') as f:
        # wavs = [()] #2000:3400
        names = list(f.keys())
        #print(f[names[0]]['metadata'].keys())
        wavs = Parallel(n_jobs=1)(delayed(_get_NR_data)(f[str(name)], 'waveform') for name in names )
        #wavs = np.stack(wavs)
        # wavs = np.fft.fft(wavs)
        params = Parallel(n_jobs=1)(delayed(_get_NR_data)(f[str(name)], 'metadata') for name in names )
        # params = np.stack(params)
        mass = 100*sxs.m_sun_in_seconds
        R = 100*1e6*sxs.parsec_in_meters
        #print(np.array(wavs).shape)
        # print(min([len(x) for x in wavs]))
        good_wavs = np.array([(len(x) ==2048) for x in wavs])
        # print(good_wavs.shape)
        wavs = np.array(wavs)[good_wavs]
        
        names = np.array(names)[good_wavs]
        params = np.array(params)[good_wavs]
        #mask params[0]<=8
        mask = params[:,0]<=8
        wavs = wavs[mask]
        params = np.array(params)[mask]
        names = np.array(names)[mask]
        [waves_sxs, params_sxs, names_sxs] = np.stack(wavs), np.stack(params), np.array(names)
        #ds = np.array([wavs, params])
        filt =  (abs(params_sxs[:,-2]) < 1e-2)*\
            (abs(params_sxs[:,1]) <= .8)*\
            (abs(params_sxs[:,2]) <= .8)*\
            (abs(waves_sxs[:,:]).sum(axis=-1)<1000)*\
            (abs(params_sxs[:,-1]) < 1e-2)*\
            (abs(waves_sxs[:,-1])<.5)
        waves_sxs = waves_sxs[filt]
        params_sxs = params_sxs[filt]
        names_sxs = names_sxs[filt]

    return waves_sxs, params_sxs, names_sxs


def split_data(X, Y, test_size=0.1, val_size=0.1, shuffle=True, random_state=42):
    """Splits the dataset into training, validation, and testing sets."""
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, Y, test_size=test_size, random_state=random_state, shuffle=shuffle)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=val_size, random_state=random_state, shuffle=shuffle)
    return X_train, X_val, X_test, y_train, y_val, y_test

def get_phase(waveform):
    phase_non = -1*np.unwrap(np.angle(waveform))/100
    out = phase_non
    phase= out-out[..., np.newaxis,0]
    return phase



def plot_initial_data(phase_data, amplitude_data, real_part_data,path='first_wave.png'):
    # Make a three subplot figure containing the phase, amplitude, and real part of the first wave in the approximant data
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(phase_data, label='Real Part')
    #plt.title('Real Part of First Wave')
    plt.xlabel('Sample Index')
    plt.ylabel('Amplitude')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(amplitude_data, label='Amplitude', color='orange')
    #plt.title('Amplitude of First Wave')
    plt.xlabel('Sample Index')
    plt.ylabel('Amplitude')
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(real_part_data, label='Waveform', color='green')
    #plt.title('Phase of First Wave')
    plt.xlabel('Sample Index')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.savefig(path)
    plt.close()


def plot_waveform(real_wave ,generated_wave, ax=None,title=False):
        ax = ax or plt.gca()
        wave_shape = real_wave.shape
        if len(wave_shape)==2:
            real_wave = real_wave[0]
            generated_wave = generated_wave[0]
        mismatch = 1 - myoverlap(real_wave, generated_wave)
        xx = np.linspace(0, 2, wave_shape[-1])
        ax.plot(xx,real_wave,color='blue',label='Real')
        ax.plot(xx,generated_wave,color='black',label='Generated',
                linestyle='--')
        ax.legend(loc='lower left')
        if title is not False:
            plt.title('Waveform with a mismatch of {}'.format(np.round(mismatch,6)))

        plt.ylabel('Strain')


        #axins = zoomed_inset_axes(ax, 0.7, loc=2,)
        axins = inset_axes(ax, width=5, height=1, loc=2)
        #axins.axis([2200, 2300, -0.5, 0.5])
        if len(wave_shape)==2:
            zoomed = real_wave[0, :wave_shape[-1]]
            zoomed_gen = generated_wave[0, :wave_shape[-1]]
        else:
            zoomed = real_wave[:wave_shape[-1]]
            zoomed_gen = generated_wave[:wave_shape[-1]]
        axins.plot(xx,zoomed,color='blue')
        axins.plot(xx,zoomed_gen,color='black',
                linestyle='--')

        #axins.contourf(x, y, z, cmap="YlGnBu_r")
        axins.set_xlim(1800/1024, 2048/1024)
        axins.set_ylim(-0.53, 0.53)
        ax.set_ylim(-0.56, 0.56)

        ax.set_xlabel(r'$Time (M_{\odot})$')
        plt.xticks(visible=False)
        plt.yticks(visible=False)
        mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="0.5")
        plt.draw()
        return ax
def save_history(history, path):
    """Save a Keras History to CSV with columns epoch, loss, val_loss, learning_rate."""
    import pandas as pd
    df = pd.DataFrame(history.history)
    if "lr" in df.columns and "learning_rate" not in df.columns:
        df = df.rename(columns={"lr": "learning_rate"})
    df.insert(0, "epoch", range(1, len(df) + 1))
    df.to_csv(path, index=False)


def plot_loss(history, path='loss.png'):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot losses on left y-axis (log scale)
    epochs = range(1, len(history.history['loss']) + 1)
    ax1.semilogy(epochs, history.history['loss'], 'b-', label='Training Loss', alpha=0.8)
    ax1.semilogy(epochs, history.history['val_loss'], 'orange', label='Validation Loss', alpha=0.8)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss (log scale)', color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot learning rate on right y-axis if available
    if 'lr' in history.history or 'learning_rate' in history.history:
        lr_key = 'lr' if 'lr' in history.history else 'learning_rate'
        ax2 = ax1.twinx()
        ax2.semilogy(epochs, history.history[lr_key], 'g--', label='Learning Rate', alpha=0.6)
        ax2.set_ylabel('Learning Rate (log scale)', color='green')
        ax2.tick_params(axis='y', labelcolor='green')
        ax2.legend(loc='upper right')
    
    plt.title('Training and Validation Loss')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_mismatch(mismatch, path='mismatch.png'):
    logbins = np.logspace(-6, 0, 20)
    plt.hist(mismatch, bins=logbins, density=False)
    plt.xlabel('Mismatch')
    plt.ylabel('Density')
    plt.title('Mismatch Distribution')
    plt.xscale('log')
    plt.savefig(path)
    plt.close()


# =====================================================================
# Higher Modes (HM) data loading utilities
# =====================================================================


def get_hm_approximant_data(approximant="NRHybSur3dq8", mode=(2, 2), N=None):
    """
    Load waveforms and parameters for a single (l, m) mode from
    the multi-mode HDF5 dataset.

    Dataset structure:
        Waveforms : shape (N_total, n_modes, waveform_length), complex128
        Parameters: shape (N_total, 3) — [q, chi_1, chi_2]

    Returns:
        waves_mode : complex ndarray of shape (N, waveform_length)
        params     : float ndarray of shape   (N, 3)
    """
    filepath = LEGACY_HM_DATASET
    mode_idx = MODE_MAP_INV[tuple(mode)]

    with h5py.File(filepath, "r") as f:
        sl = slice(0, N) if N is not None else slice(None)
        waves_mode = f["Waveforms"][sl, mode_idx, :]
        params = f["Parameters"][sl]

    return waves_mode, params


def get_sxs_hm_data(mode=(2, 2), target_length=8192):
    """
    Load SXS NR waveforms for a specific (l, m) mode from the
    multi-mode SXS HDF5 file, resampled to target_length.

    Returns:
        waves_filtered : complex ndarray (N_good, target_length)
        params_filtered: float ndarray   (N_good, 3) — [1/q, chi_1z, chi_2z]
        names_filtered : string ndarray  (N_good,)
    """
    from scipy.signal import resample

    mode_str = str(mode).replace(" ", "")
    native_length = 8192  # Original length of SXS waveforms

    with h5py.File(SXS_HM_PATH, "r") as f:
        names = list(f.keys())
        waves = []
        params_list = []
        valid_names = []

        for name in names:
            grp = f[name]
            if "waveform" not in grp:
                continue
            if mode_str not in grp["waveform"]:
                continue
            wf = grp["waveform"][mode_str][:]
            if len(wf) != native_length:
                continue

            try:
                mg = grp["metadata"]
                q = float(mg["mass_ratio"][()])
                s1 = mg["dimensionless_spin1"][:]
                s2 = mg["dimensionless_spin2"][:]
                ecc = float(mg["eccentricity"][()])
            except Exception:
                continue

            if q < 1.0:
                q = 1.0 / q
            s1z = float(s1[2]) if len(s1) >= 3 else float(s1[()])
            s2z = float(s2[2]) if len(s2) >= 3 else float(s2[()])

            if q > 8 or abs(s1z) > 0.8 or abs(s2z) > 0.8:
                continue
            if abs(ecc) >= 1e-2:
                continue
            if np.sum(np.abs(wf)) > 2000 or abs(wf[-1]) > 0.5:
                continue

            if target_length != native_length:
                wf = resample(wf, target_length)

            waves.append(wf)
            params_list.append([1.0 / q, s1z, s2z])
            valid_names.append(name)
        print(f"Loaded {len(waves)} waveforms for mode {mode} from SXS dataset.")

    return np.array(waves), np.array(params_list), np.array(valid_names)
