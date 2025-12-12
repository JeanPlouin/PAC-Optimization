import pandas as pd
df = pd.read_csv('phases_detected.csv', parse_dates=['start','end'])
cold_phases = df[(df['mean_ext'] >= -5) & (df['mean_ext'] <= 5)]
warm_phases = df[(df['mean_ext'] >= 10) & (df['mean_ext'] <= 15)]
print(f'Phases froides (-5 à 5°C): {len(cold_phases)}')
print(f'Phases chaudes (10 à 15°C): {len(warm_phases)}')
if len(cold_phases) > 0:
    cold = cold_phases.iloc[0]
    print('\nExemple phase froide:')
    print(f'T_ext moyenne: {cold["mean_ext"]:.2f}°C')
    print(f'Durée: {cold["duration_h"]:.2f}h')
    print(f'DeltaT: {cold["deltaT"]:.2f}°C')
    print(f'Rate: {cold["rate"]:.3f}°C/h')
    print(f'Temp départ eau: {cold["mean_depart"]:.2f}°C')
    print(f'Temp retour eau: {cold["mean_retour"]:.2f}°C')
    delta_eau = cold['mean_depart'] - cold['mean_retour']
    print(f'Delta eau: {delta_eau:.2f}°C')
if len(warm_phases) > 0:
    warm = warm_phases.iloc[0]
    print('\nExemple phase chaude:')
    print(f'T_ext moyenne: {warm["mean_ext"]:.2f}°C')
    print(f'Durée: {warm["duration_h"]:.2f}h')
    print(f'DeltaT: {warm["deltaT"]:.2f}°C')
    print(f'Rate: {warm["rate"]:.3f}°C/h')
    print(f'Temp départ eau: {warm["mean_depart"]:.2f}°C')
    print(f'Temp retour eau: {warm["mean_retour"]:.2f}°C')
    delta_eau = warm['mean_depart'] - warm['mean_retour']
    print(f'Delta eau: {delta_eau:.2f}°C')