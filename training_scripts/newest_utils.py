import pycbc
from pycbc import conversions, filter
import h5py
import numpy as np
from joblib import Parallel, delayed
import sxs
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

approximant_path  = '/almacen/tasos/datasets/NRHybSur3dq8_dataset.hdf'
old_approximant_path = '/lhome/ext/uv098/uv0985/scratch/osvaldogramaxo/ninasos_dss/nonhyb_noprec_dataset_q8.hdf'
SXS_path = '/almacen/tasos/datasets/sxs_waveforms.h5'
from newest_models import myoverlap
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
            (abs(params_sxs[:,1]) <= .8)*\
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


def plot_waveform(real_wave ,generated_wave, ax=None):
        ax = ax or plt.gca()
        mismatch = 1 - myoverlap(real_wave, generated_wave)
        xx = np.linspace(0, 2, 2048)
        ax.plot(xx,real_wave,color='blue',label='Real')
        ax.plot(xx,generated_wave,color='black',label='Generated',
                linestyle='--')
        ax.legend(loc='lower left')

        plt.title('Waveform with a mismatch of {}'.format(np.round(mismatch,6)))

        plt.ylabel('Strain')


        #axins = zoomed_inset_axes(ax, 0.7, loc=2,)
        axins = inset_axes(ax, width=5, height=1, loc=2)
        #axins.axis([2200, 2300, -0.5, 0.5])

        zoomed = real_wave[:2048]
        zoomed_gen = generated_wave[:2048]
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
def plot_loss(history, path='loss.png'):
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(path)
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
    
