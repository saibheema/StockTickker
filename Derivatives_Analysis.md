# Derivatives Analysis & Formulas

This document outlines standard methods and formulas for interpreting Open Interest (OI), Futures Volume, and Option Chain data to predict stock price movements and identify support/resistance levels.

## 1. Predicting Price Top/Bottom (Ceiling/Floor) for Expiry

While there is no single "magic formula," traders use a combination of **Max Pain**, **Put-Call Ratio (PCR)**, and **OI Concentration** to estimate the expiry range.

### A. Max Pain Theory (Expiry Convergence)
The "Max Pain" price is the strike price where option writers (sellers) would lose the least amount of money. The stock price tends to gravitate towards this level at expiry.

*   **Method:**
    1.  List all active strike prices.
    2.  For each strike, calculate the total loss for Call Writers if the stock expires at that strike:
        *   `Loss_Call = Σ [Open Interest_Call * (Expiry Price - Strike Price)]` for all ITM calls.
    3.  Calculate the total loss for Put Writers:
        *   `Loss_Put = Σ [Open Interest_Put * (Strike Price - Expiry Price)]` for all ITM puts.
    4.  Sum `Loss_Call + Loss_Put` for each potential expiry strike.
    5.  **Result:** The strike with the **lowest total loss** is the Max Pain level (Predicted Expiry Price).

### B. Put-Call Ratio (PCR)
PCR helps identify overbought (top) or oversold (bottom) conditions.

*   **Formula:** $$PCR = \frac{\text{Total Put Open Interest}}{\text{Total Call Open Interest}}$$
*   **Interpretation:**
    *   **PCR > 1.5:** Extremely Bullish (Oversold, potential **Bottom/Floor**). Expect reversal up.
    *   **PCR < 0.5:** Extremely Bearish (Overbought, potential **Top/Ceiling**). Expect reversal down.
    *   **PCR ~ 1.0:** Neutral.

## 2. Open Interest & Price Interpretation Matrix

This matrix helps identify the market sentiment based on the correlation between Price change and Open Interest change.

| Price Change | Open Interest Change | Interpretation | Sentiment | Action |
| :--- | :--- | :--- | :--- | :--- |
| **Increase** ($\uparrow$) | **Increase** ($\uparrow$) | **Long Buildup** | Bullish | New money entering to buy. Trend is strong. |
| **Decrease** ($\downarrow$) | **Increase** ($\uparrow$) | **Short Buildup** | Bearish | New money entering to sell. Trend is strong. |
| **Decrease** ($\downarrow$) | **Decrease** ($\downarrow$) | **Long Unwinding** | Bearish | Buyers are booking profits/exiting. Trend weakening. |
| **Increase** ($\uparrow$) | **Decrease** ($\downarrow$) | **Short Covering** | Bullish | Sellers are exiting (buying back) to cut losses. |

### Volume Confirmation
Volume acts as a confirmation signal for the above trends.
*   **Price $\uparrow$ + Volume $\uparrow$:** Strong Bullish.
*   **Price $\downarrow$ + Volume $\uparrow$:** Strong Bearish.
*   **Price $\uparrow$ + Volume $\downarrow$:** Weak Bullish (Lack of conviction).
*   **Price $\downarrow$ + Volume $\downarrow$:** Weak Bearish (Selling pressure drying up).

## 3. Calculating Support & Resistance from Option Chain

Option writers (institutions) are generally considered the "smart money." Their positions define the market boundaries.

### A. Resistance (Ceiling)
*   **Primary Indicator:** The Strike Price with the **Highest Call Open Interest (OI)**.
    *   *Logic:* Call writers do not expect the price to go above this level.
*   **Secondary Indicator:** Significant **Change in Call OI** (positive change) at a specific strike indicates strengthening resistance.

### B. Support (Floor)
*   **Primary Indicator:** The Strike Price with the **Highest Put Open Interest (OI)**.
    *   *Logic:* Put writers do not expect the price to fall below this level.
*   **Secondary Indicator:** Significant **Change in Put OI** (positive change) at a specific strike indicates strengthening support.

### C. Breakouts & Breakdowns
*   **Bullish Breakout:** If Price crosses the Resistance Strike AND Call OI at that strike **decreases** (Short Covering), the resistance is broken.
*   **Bearish Breakdown:** If Price falls below the Support Strike AND Put OI at that strike **decreases** (Long Unwinding), the support is broken.
