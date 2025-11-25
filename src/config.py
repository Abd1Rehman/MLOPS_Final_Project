# File: src/config.py
# Shared configuration to ensure server and clients use the same input dimension

ALL_FEATURES = [
    # Air quality features (13)
    'CO(GT)','PT08.S1(CO)','NMHC(GT)','C6H6(GT)','PT08.S2(NMHC)',
    'NOx(GT)','PT08.S3(NOx)','NO2(GT)','PT08.S4(NO2)','PT08.S5(O3)',
    'T','RH','AH',
    # Weather features (5)
    'Data.Temperature.Avg Temp','Data.Temperature.Max Temp','Data.Temperature.Min Temp',
    'Data.Wind.Speed','Data.Precipitation',
    # Wearable features (6)
    'steps','calories_burned','distance_km','active_minutes','sleep_hours','heart_rate_avg'
]

INPUT_DIM = len(ALL_FEATURES)  # 24