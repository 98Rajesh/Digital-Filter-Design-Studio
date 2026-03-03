# examples/stm32_lms_filter/example.py
"""
Example: Adaptive LMS Filter for STM32
"""

import numpy as np
import matplotlib.pyplot as plt
from src.core.dsp_engine import DSPEngine, FilterInstance, FilterSpecs, FilterFamily
from src.core.fixed_point import FixedPointSimulator, FixedPointConfig, QFormat

def example_lms_filter():
    """Demonstrate adaptive noise cancellation"""
    
    # Generate test signal
    fs = 1000  # Hz
    t = np.arange(0, 1, 1/fs)
    
    # Desired signal (sine wave)
    f0 = 50  # Hz
    d = np.sin(2 * np.pi * f0 * t)
    
    # Noise (correlated)
    noise = 0.5 * np.random.randn(len(t))
    x = d + noise  # Noisy input
    
    # Reference noise (correlated with noise)
    ref_noise = 0.8 * noise + 0.1 * np.random.randn(len(t))
    
    # LMS filter parameters
    M = 32  # Filter order
    mu = 0.01  # Step size
    
    # LMS algorithm
    w = np.zeros(M)
    y = np.zeros(len(t))
    e = np.zeros(len(t))
    
    for n in range(M, len(t)):
        x_n = ref_noise[n-M:n][::-1]
        y[n] = np.dot(w, x_n)
        e[n] = x[n] - y[n]
        w = w + 2 * mu * e[n] * x_n
    
    # Plot results
    plt.figure(figsize=(12, 8))
    
    plt.subplot(3, 1, 1)
    plt.plot(t, d, label='Original')
    plt.plot(t, x, label='Noisy')
    plt.legend()
    plt.title('Signal')
    
    plt.subplot(3, 1, 2)
    plt.plot(t, e, label='Filtered')
    plt.legend()
    plt.title('LMS Output')
    
    plt.subplot(3, 1, 3)
    plt.specgram(e, Fs=fs)
    plt.title('Spectrogram')
    
    plt.tight_layout()
    plt.show()
    
    # Generate CMSIS-DSP code for STM32
    print("/* CMSIS-DSP LMS Filter for STM32 */")
    print(f"""
#define LMS_M {M}
float32_t lms_state[LMS_M];
float32_t lms_coeffs[LMS_M] = {{0}};

arm_lms_instance_f32 lms_inst;
arm_lms_init_f32(&lms_inst, LMS_M, lms_coeffs, lms_state, mu, 1);
""")

if __name__ == "__main__":
    example_lms_filter()