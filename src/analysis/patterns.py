import numpy as np
import pandas as pd
from scipy.signal import find_peaks

def identify_patterns(df, window=20):
    """
    Identifies technical chart patterns:
    - Double Top / Bottom
    - Head and Shoulders / Inverted H&S
    - Rising / Falling Wedge (Simplified as trend convergence)
    
    Returns a dictionary of detected patterns (True/False) and their confidence.
    """
    # We need a clean series of Highs and Lows
    highs = df['High'].values
    lows = df['Low'].values
    close = df['Close'].values
    
    patterns = {
        'Double_Top': False,
        'Double_Bottom': False,
        'Head_Shoulders': False,
        'Inv_Head_Shoulders': False,
        'Rising_Wedge': False,
        'Falling_Wedge': False
    }
    
    # 1. Find Peaks and Troughs
    # distance=5 ensures we don't pick up every tiny jitter
    peaks, _ = find_peaks(highs, distance=5)
    troughs, _ = find_peaks(-lows, distance=5)
    
    if len(peaks) < 3 or len(troughs) < 3:
        return patterns
        
    # Get the last few peaks/troughs for recent pattern detection
    last_peaks = peaks[-3:]
    last_troughs = troughs[-3:]
    
    peak_vals = highs[last_peaks]
    trough_vals = lows[last_troughs]
    
    # --- Double Top ---
    # Two peaks of roughly equal height, separated by a trough
    if len(peak_vals) >= 2:
        p1, p2 = peak_vals[-2], peak_vals[-1]
        # Check if peaks are within 1% of each other
        if abs(p1 - p2) / p1 < 0.01:
            patterns['Double_Top'] = True
            
    # --- Double Bottom ---
    if len(trough_vals) >= 2:
        t1, t2 = trough_vals[-2], trough_vals[-1]
        if abs(t1 - t2) / abs(t1) < 0.01:
            patterns['Double_Bottom'] = True
            
    # --- Head and Shoulders ---
    # Left Shoulder (LS), Head (H), Right Shoulder (RS)
    # H > LS, H > RS, LS ~= RS
    if len(peak_vals) >= 3:
        ls, h, rs = peak_vals[-3], peak_vals[-2], peak_vals[-1]
        if h > ls and h > rs:
            if abs(ls - rs) / ls < 0.02: # Shoulders roughly equal
                patterns['Head_Shoulders'] = True
                
    # --- Inverted Head and Shoulders ---
    # Lows: LS, H, RS. H < LS, H < RS.
    if len(trough_vals) >= 3:
        ls, h, rs = trough_vals[-3], trough_vals[-2], trough_vals[-1]
        if h < ls and h < rs:
            if abs(ls - rs) / abs(ls) < 0.02:
                patterns['Inv_Head_Shoulders'] = True
                
    # --- Wedges (Simplified) ---
    # Rising Wedge: Higher Highs AND Higher Lows, but lines converging
    # Falling Wedge: Lower Highs AND Lower Lows, but lines converging
    
    # We need at least 2 peaks and 2 troughs to define lines
    if len(peak_vals) >= 2 and len(trough_vals) >= 2:
        # Slopes
        peak_slope = (peak_vals[-1] - peak_vals[-2]) / (last_peaks[-1] - last_peaks[-2])
        trough_slope = (trough_vals[-1] - trough_vals[-2]) / (last_troughs[-1] - last_troughs[-2])
        
        # Rising Wedge: Both slopes positive, but Peak slope < Trough slope (converging up)
        if peak_slope > 0 and trough_slope > 0:
            if peak_slope < trough_slope:
                patterns['Rising_Wedge'] = True # Bearish
                
        # Falling Wedge: Both slopes negative, but Peak slope > Trough slope (converging down)
        if peak_slope < 0 and trough_slope < 0:
            if peak_slope > trough_slope: # Note: negative numbers logic
                patterns['Falling_Wedge'] = True # Bullish
                
    return patterns
