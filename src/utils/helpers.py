import pandas as pd

def remove_tz(data):
    """
    Removes timezone information from a pandas DataFrame or Series index.
    """
    if data.empty: return data
    if isinstance(data.index, pd.DatetimeIndex):
        try:
            data.index = data.index.tz_localize(None)
        except TypeError:
            # Likely already tz-aware, try converting
            try:
                data.index = data.index.tz_convert(None)
            except:
                pass
    return data
