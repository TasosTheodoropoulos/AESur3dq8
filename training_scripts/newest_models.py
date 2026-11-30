
import tensorflow as tf
from tensorflow.keras import backend as K
import numpy as np

from tensorflow.keras.models import Model, load_model, Sequential
from tensorflow.keras.layers import Dense, Input

from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers
from tensorflow.keras.layers import Input, Dense, Concatenate



def myoverlap(h1, h2, dt=2 * 4.925794970773135e-06, df=None):
    # h1_f = torch.fft.fft(h1)*dt
    # print("h1.shape:", h1.shape)
    h1_f = tf.signal.fft(h1) * dt
    h2_f = tf.signal.fft(h2) * dt
    # h2_f = torch.fft.fft(h2)*dt
    # print(h1.shape, h2.shape,dt)

    df = 1.0 / h1.shape[-1] / dt
    sig_norm = 4 * df

    # sig1 = torch.sqrt((h1_f.conj()*h1_f).sum(axis=-1).real*sig_norm)
    # sig1 = torch.sqrt((tf.math.reduce_sum(tf.math.conj(h1_f)*h1_f,axis=-1)).real*sig_norm)
    sig1 = K.sqrt(
        tf.math.real(tf.math.reduce_sum(tf.math.conj(h1_f) * h1_f, axis=-1))
        * sig_norm
    )
    sig2 = K.sqrt(
        tf.math.real(tf.math.reduce_sum(tf.math.conj(h2_f) * h2_f, axis=-1))
        * sig_norm
    )
    # sig1 = K.sqrt(tf.cast((tf.math.reduce_sum(tf.math.conj(h1_f)*h1_f,axis=-1)),tf.complex64)*sig_norm)
    # sig2 = K.sqrt(tf.cast((tf.math.reduce_sum(tf.math.conj(h2_f)*h2_f,axis=-1)),tf.complex64)*sig_norm)
    # sig2 = torch.sqrt((h2_f.conj()*h2_f).sum(axis=-1).real*sig_norm)
    norm = 1 / sig1 / sig2
    inner = tf.math.real(
        tf.math.reduce_sum((tf.math.conj(h1_f) * h2_f), axis=-1)
    )
    # print((tf.math.conj(h1_f)*h2_f).shape)
    overl = 4 * df * inner * norm
    # print(K.mean(overl))

    return overl  # K.mean(overl)


@tf.keras.utils.register_keras_serializable()
def loss_function(true_waveforms, predicted_waveforms):
    real_true = true_waveforms[:, 0]
    imag_true = true_waveforms[:, 1]
    real_pred = predicted_waveforms[:,0]
    imag_pred = predicted_waveforms[:,1]

    real_mae = tf.keras.metrics.MeanAbsoluteError()(real_true, real_pred)
    imag_mae = tf.keras.metrics.MeanAbsoluteError()(imag_true, imag_pred)

    true_waveforms = tf.complex(real_true, imag_true)
    predicted_waveforms = tf.complex(real_pred, imag_pred)

    waveform_mae = tf.keras.metrics.MeanAbsoluteError()(
        tf.abs(true_waveforms), tf.abs(predicted_waveforms)
    )

    match = myoverlap(true_waveforms, predicted_waveforms)
    match_mae = 1.0 - tf.cast(match, tf.float32)

    loss = (
        real_mae
        + imag_mae
        + (tf.math.log(match_mae) + tf.math.log(tf.abs(match_mae)))
        * 0.5
        / tf.math.log(10.0)
    )
    return loss


def get_ae(Input_shape, latent_dim, regulariser, neurons_unit=128, activ="leaky_relu", out_activ="linear"):
    inputs = tf.keras.Input(shape=(Input_shape,), name="input_waveform")
    x = tf.keras.layers.Dense(
        8*neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(inputs)
    x = tf.keras.layers.Dense(
        4*neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(x)
    x = tf.keras.layers.Dense(
        2*neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(x)
    x = tf.keras.layers.Dense(
        neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(x)
    if regulariser:
        latent = tf.keras.layers.Dense(
            latent_dim,
            activation="linear",
            kernel_initializer="he_uniform",
            activity_regularizer=tf.keras.regularizers.l2(regulariser),
            name="latent_space",
        )(x)
    else:
        latent = tf.keras.layers.Dense(
            latent_dim,
            activation="linear",
            kernel_initializer="he_uniform",
            name="latent_space",
        )(x)
    x = tf.keras.layers.Dense(
        neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(latent)
    x = tf.keras.layers.Dense(
        2*neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(x)
    x = tf.keras.layers.Dense(
        4*neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(x)
    x = tf.keras.layers.Dense(
        8*neurons_unit, activation=activ, kernel_initializer="he_uniform"
    )(x)
    x = tf.keras.layers.Dense(
        Input_shape, activation=out_activ, kernel_initializer="he_uniform"
    )(x)
    return (
        tf.keras.Model(inputs=inputs, outputs=latent, name="encoder"),
        tf.keras.Model(inputs=latent, outputs=x, name="decoder"),
        tf.keras.Model(inputs=inputs, outputs=x, name="autoencoder"),
    )


# Full model
def get_full(
    encoder,
    decoder,
    trainable=True,
    labels=3,
    latent_size=24,
    neurons_units=64,
    activ="leaky_relu",
    out_activ="linear",
):
    inp = tf.keras.Input((labels,))
    x = tf.keras.layers.Dense(neurons_units, activation=activ)(inp)
    x = tf.keras.layers.Dense(4 * neurons_units, activation=activ)(x)
    x = tf.keras.layers.Dense(4 * neurons_units, activation=activ)(x)
    if encoder:
        try:
            try:
                latent_layer = encoder.get_layer("latent_amplitude")
            except ValueError:
                latent_layer = encoder.get_layer("latent_space")
            
            # Dynamically determine the expected input dimension of the latent layer
            try:
                enc_neurons_unit = latent_layer.input.shape[-1]
            except Exception:
                enc_neurons_unit = latent_layer.weights[0].shape[0]
            
            x = tf.keras.layers.Dense(enc_neurons_unit, activation=activ)(x)
            opt = latent_layer(x)
        except Exception:
            x = tf.keras.layers.Dense(neurons_units, activation=activ)(x)
            opt = tf.keras.layers.Dense(latent_size, activation=out_activ, name="latent_fallback")(x)
    else:
        x = tf.keras.layers.Dense(neurons_units, activation=activ)(x)
        opt = tf.keras.layers.Dense(latent_size, activation=out_activ, name="latent")(x)

    decoder.trainable = trainable

    xx = decoder(opt)

    full_model = tf.keras.models.Model(inputs=inp, outputs=xx)

    return full_model


####################################################################
################### Match function #################################
####################################################################



# Define custom loss function that takes:

#@tf.keras.saving.register_keras_serializable()


@tf.keras.utils.register_keras_serializable()
def loss_f(yTrue, yPred):
    print(tf.shape(yTrue), tf.shape(yPred))
    x1True = yTrue[0]
    x2True = yTrue[1:]

    x1Pred = yPred[0]
    x2Pred = yPred[1:]
    print(tf.shape(x1True), tf.shape(x1Pred))
    # ...rest of your code...
    mae1 = K.mean(K.abs(x1True - x1Pred))
    mae2 = K.mean(K.abs(x2True - x2Pred))
    # Xreiazetai kapou *100?
    wave = tf.cast(x1True, tf.complex64) * np.exp(1) ** (
        1j *433* (tf.cast(x2True, tf.complex64))
    )
    wavepred = tf.cast(x1Pred, tf.complex64) * tf.math.exp(
        1j *433* (tf.cast(x2Pred, tf.complex64))
    )

    mae3 = K.mean(K.abs(tf.cast(wave, tf.float32) - tf.cast(wavepred, tf.float32)))

    # vec1 = pycbc.types.timeseries.TimeSeries(wave,delta_t = 2*4.925794970773135e-06)
    # vec2 = pycbc.types.timeseries.TimeSeries(wavepred[idx],delta_t = 2*4.925794970773135e-06)
    match_01 = myoverlap(
        wave, wavepred
    )  # filter.matchedfilter.optimized_match(vec1, vec2)
    # match_01 = (myoverlap(tf.math.real(wave),tf.math.real(wavepred))+myoverlap(tf.math.imag(wave),tf.math.imag(wavepred)))/2
    # match_01 = tf.keras.losses.CosineSimilarity()(wave,wavepred)
    mae3 = 1 - tf.cast(match_01, tf.float32)
    
    mae4 = 1- tf.cast(tf.math.imag(match_01), tf.float32)
    mae3 = tf.math.abs(mae3+1e-15)
    mae4 = tf.math.abs(mae4+1e-15)
    # Cummulative sum over every wave on the batch
    test = tf.cumsum(tf.cast(wave,tf.float32), axis = 1)
    # Print shape of test
    # tf.print(test)

    #test_fact = K.max(test)
    #print(test_fact)
    #mae4 = tf.math.abs(mae4+1e-15)
    # Cummulative sum over every wave on the batch
    #test = tf.cumsum(tf.cast(wave,tf.float32), axis = 1)
    # Print shape of test
    # tf.print(test)

    test_fact = K.max(test)
    # print(test_fact)

    loss = (mae1 + mae2)+(K.log(mae3) + K.log(mae4))*0.5/K.log(10.)  # 1*(mae1+100*mae2)+K.log(mae3)
    #loss = 
    #loss = (mae1 + 100 * mae2) + K.log(mae3)/K.log(10.)# + K.log(mae4))*0.5/K.log(10.)  
    #loss =  test_fact*(mae1+100*mae2)+K.log(mae3)
    #loss = mae1 + 100*mae2 +mae3
    return K.log(mae4)*0.5/K.log(10.)
def get_aes2(
    Input_shape=2048,
    # lab = 2,
    lat=128,
    regulariser=True,
    reg=10e-3,
    loss_01=loss_f,
):
    # Input_shape = 2048
    inp = Input((Input_shape,))

    x = Dense(Input_shape, activation="leaky_relu", kernel_initializer="he_uniform")(
        inp
    )
    x = Dense(1024, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(1024, activation = 'leaky_relu', kernel_initializer = 'he_uniform')(x)

    x = Dense(512, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(512, activation = 'leaky_relu', kernel_initializer = 'he_uniform')(x)
    x = Dense(256, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(256)(x)

    input_lab = Input((Input_shape,))
    y = Dense(Input_shape, activation="leaky_relu", kernel_initializer="he_uniform")(
        input_lab
    )
    y = Dense(1024, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(1024, activation = 'leaky_relu', kernel_initializer = 'he_uniform')(y)

    y = Dense(512, activation = 'leaky_relu', kernel_initializer = 'he_uniform')(y)
    y = Dense(512, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(256, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(256)(y)
    # x = Concatenate()([x, y])
    # x = Dense(256)(x)
    if regulariser:
        opt_enc = Dense(
            lat, activity_regularizer=regularizers.l1(reg), name="latent_amplitude"
        )(x)
        opt_enc_2 = Dense(
            lat, activity_regularizer=regularizers.l1(reg), name="latent_phase"
        )(y)
    else:
        opt_enc = Dense(lat, name="latent_amplitude")(x)
        opt_enc_2 = Dense(lat, name="latent_phase")(y)

    encoder_xl = Model(inputs=[inp], outputs=opt_enc)
    encoder_xl_2 = Model(inputs=[input_lab], outputs=opt_enc_2)

    x = Dense(256)(opt_enc)
    x = Dense(256, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(512, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(512, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(1024, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(1024, activation="leaky_relu", kernel_initializer="he_uniform")(x)
    x = Dense(Input_shape)(x)

    opt = Dense(Input_shape, name="amplitude")(x)

    y = Dense(256)(opt_enc_2)
    y = Dense(256, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(512, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(512, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(1024, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(1024, activation="leaky_relu", kernel_initializer="he_uniform")(y)
    y = Dense(Input_shape)(y)

    opt2 = Dense(Input_shape, name="phase")(y)
    # opt2 = Dense(2)(x)
    singleOut = Concatenate()([opt, opt2])

    # wave = np.multiply(amplitude,np.exp(1j*(phase)))
    decoder_xl = Model(inputs=opt_enc, outputs=[opt])
    decoder_xl_2 = Model(inputs=opt_enc_2, outputs=[opt2])

    autoencoder_xl = Model(inputs=[inp, input_lab], outputs=singleOut)  # [opt,opt2])

    autoencoder_xl.compile(
        optimizer=tf.keras.optimizers.Adam(
            global_clipnorm=0.1,
              learning_rate=0.0001),
        loss=loss_01,
    )
    return encoder_xl, encoder_xl_2, decoder_xl, decoder_xl_2, autoencoder_xl