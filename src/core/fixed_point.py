# src/core/fixed_point.py
"""
STM32/CMSIS-DSP FIXED-POINT EMULATION
Q7, Q15, Q31 arithmetic with saturation
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Tuple, Optional

class QFormat(Enum):
    Q7 = (1, 7, 8)    # sign, fractional bits, total bits
    Q15 = (1, 15, 16)
    Q31 = (1, 31, 32)
    FLOAT32 = (0, 0, 32)
    FLOAT64 = (0, 0, 64)

@dataclass
class FixedPointConfig:
    """Fixed-point configuration"""
    format: QFormat
    saturation: bool = True
    rounding: str = 'round'  # 'round', 'floor', 'ceil'
    overflow_mode: str = 'saturate'  # 'saturate', 'wrap'

class FixedPointSimulator:
    """Emulate fixed-point arithmetic for embedded validation"""
    
    def __init__(self, config: FixedPointConfig):
        self.config = config
        self.overflow_count = 0
        self.saturation_count = 0
        
    def float_to_fixed(self, x: float) -> int:
        """Convert float to fixed-point integer"""
        if self.config.format == QFormat.FLOAT32:
            return np.float32(x)
        elif self.config.format == QFormat.FLOAT64:
            return np.float64(x)
            
        sign, frac, total = self.config.format.value
        scale = 1 << frac
        
        # Scale and quantize
        if self.config.rounding == 'round':
            fixed = int(np.round(x * scale))
        elif self.config.rounding == 'floor':
            fixed = int(np.floor(x * scale))
        else:  # ceil
            fixed = int(np.ceil(x * scale))
            
        # Apply saturation/wrap
        max_val = (1 << (total - 1)) - 1
        min_val = -(1 << (total - 1))
        
        if fixed > max_val:
            self.overflow_count += 1
            if self.config.saturation:
                self.saturation_count += 1
                return max_val
            return fixed & ((1 << total) - 1)
        elif fixed < min_val:
            self.overflow_count += 1
            if self.config.saturation:
                self.saturation_count += 1
                return min_val
            return fixed & ((1 << total) - 1)
            
        return fixed
    
    def fixed_to_float(self, fixed: int) -> float:
        """Convert fixed-point integer back to float"""
        if self.config.format in [QFormat.FLOAT32, QFormat.FLOAT64]:
            return float(fixed)
            
        sign, frac, total = self.config.format.value
        scale = 1 << frac
        
        # Handle sign extension
        if fixed & (1 << (total - 1)):
            fixed = fixed - (1 << total)
            
        return fixed / scale
    
    def quantize_coefficients(self, coeffs: np.ndarray) -> np.ndarray:
        """Quantize filter coefficients"""
        quantized = np.zeros_like(coeffs)
        for i, c in enumerate(coeffs):
            quantized[i] = self.float_to_fixed(c)
        return quantized
    
    def analyze_quantization_error(self, 
                                 original: np.ndarray,
                                 quantized: np.ndarray) -> dict:
        """Analyze quantization effects"""
        error = original - quantized
        
        return {
            'max_error': np.max(np.abs(error)),
            'mean_error': np.mean(np.abs(error)),
            'rms_error': np.sqrt(np.mean(error**2)),
            'snr_db': 20 * np.log10(np.linalg.norm(original) / 
                                    (np.linalg.norm(error) + 1e-12)),
            'overflow_count': self.overflow_count,
            'saturation_count': self.saturation_count
        }
    
    def simulate_fir(self, 
                    data: np.ndarray, 
                    coeffs: np.ndarray,
                    accumulator_bits: int = 40) -> np.ndarray:
        """Simulate fixed-point FIR with accumulator"""
        output = np.zeros(len(data))
        state = np.zeros(len(coeffs))
        
        for i in range(len(data)):
            # Update state buffer
            state = np.roll(state, 1)
            state[0] = self.float_to_fixed(data[i])
            
            # MAC operations with accumulator
            acc = 0
            for j in range(len(coeffs)):
                prod = state[j] * coeffs[j]
                # Simulate accumulator width
                acc = (acc + prod) & ((1 << accumulator_bits) - 1)
                
            # Quantize output
            output[i] = self.fixed_to_float(acc)
            
        return output
    
    def detect_limit_cycles(self, 
                           filter_instance, 
                           test_signal: np.ndarray,
                           tolerance: float = 1e-6) -> bool:
        """Detect limit cycles in recursive filters"""
        # Run filter with zero input after signal
        output1 = filter_instance.process(test_signal)
        output2 = filter_instance.process(np.zeros(len(test_signal)))
        
        # Check for oscillations
        if len(output2) > 10:
            fft = np.fft.rfft(output2[-100:])
            dominant = np.argmax(np.abs(fft[1:])) + 1
            amplitude = np.abs(fft[dominant]) / len(output2)
            
            return amplitude > tolerance
            
        return False

# Example: CMSIS-DSP compatibility layer
class CMSISDSPCompat:
    """Generate CMSIS-DSP compatible structures"""
    
    @staticmethod
    def arm_fir_instance_f32(name: str, coeffs: np.ndarray) -> str:
        """Generate ARM FIR instance"""
        return f"""
arm_fir_instance_f32 {name}_instance;
float32_t {name}_state[{len(coeffs) + 100}];
const float32_t {name}_coeffs[{len(coeffs)}] = {{
    {', '.join([f'{c:.8f}f' for c in coeffs])}
}};

arm_fir_init_f32(&{name}_instance, {len(coeffs)}, 
                 (float32_t *)&{name}_coeffs[0], 
                 &{name}_state[0], {len(coeffs)});
"""
    
    @staticmethod
    def arm_biquad_cascade_df2T_instance_f32(name: str, 
                                            sos: np.ndarray) -> str:
        """Generate ARM biquad cascade instance"""
        num_stages = len(sos)
        return f"""
arm_biquad_casd_df1_inst_f32 {name}_instance;
float32_t {name}_state[{num_stages * 4}];
float32_t {name}_coeffs[{num_stages * 5}] = {{
    {', '.join([f'{c:.8f}f' for row in sos for c in row])}
}};

arm_biquad_cascade_df1_init_f32(&{name}_instance, {num_stages}, 
                                {name}_coeffs, {name}_state);
"""