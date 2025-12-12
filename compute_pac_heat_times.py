import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys

fn = 'history.csv'
df = pd.read_csv(fn)

# entity ids (adapte si besoin)
E_EXT = 'sensor.maison_temperature_exterieure'
E_AMB = 'sensor.maison_zone_1_temperature_ambiante'

# préparer séries
df['last_changed'] = pd.to_datetime(df['last_changed'])
df['state'] = pd.to_numeric(df['state'], errors='coerce')

df_ext = df[df['entity_id'] == E_EXT].sort_values('last_changed')[['last_changed','state']].rename(columns={'state':'temp_ext'})
df_amb = df[df['entity_id'] == E_AMB].sort_values('last_changed')[['last_changed','state']].rename(columns={'state':'temp_amb'})

if df_amb.empty:
    print("Aucune donnée ambiante (capteur) trouvée pour", E_AMB)
    sys.exit(1)
if df_ext.empty:
    print("Aucune donnée extérieure trouvée pour", E_EXT)
    sys.exit(1)

# aligner séries (merge_asof nearest, tolérer 15 minutes)
df_amb = df_amb.reset_index(drop=True)
df_ext = df_ext.reset_index(drop=True)
merged = pd.merge_asof(df_amb, df_ext, on='last_changed', direction='nearest', tolerance=pd.Timedelta('15min'))
merged = merged.dropna(subset=['temp_amb']).reset_index(drop=True)

# détecter montées (chauffe) par pente positive entre échantillons
merged['dt_h'] = merged['last_changed'].diff().dt.total_seconds().div(3600).fillna(0)
merged['dT'] = merged['temp_amb'].diff().fillna(0)
merged['heating_point'] = merged['dT'] > 0

# regrouper segments contigus de chauffe
merged['group'] = (merged['heating_point'] != merged['heating_point'].shift(1)).cumsum()

# paramètres
MIN_DURATION_H = 0.1      # durée minimale phase (h)
MIN_DELTA_T = 0.1        # deltaT minimal pour considérer la phase
MAX_REASONABLE_TIME_H = 50.0  # rejeter temps > seuil comme outlier
DELTA_TARGET = 3.0       # 16->19

def interp_time_for_target(times, temps, target):
    # times: DatetimeIndex or array, temps: array floats
    for i in range(1, len(temps)):
        T0, T1 = temps[i-1], temps[i]
        if (T0 <= target <= T1) or (T0 >= target >= T1):
            t0 = pd.to_datetime(times[i-1])
            t1 = pd.to_datetime(times[i])
            if T1 == T0:
                return t1
            frac = (target - T0) / (T1 - T0)
            return t0 + (t1 - t0) * frac
    return None

phases = []
for g, grp in merged.groupby('group'):
    if not grp['heating_point'].any():
        continue
    start = grp['last_changed'].iloc[0]
    end = grp['last_changed'].iloc[-1]
    duration_h = (end - start).total_seconds() / 3600.0
    if duration_h < MIN_DURATION_H:
        continue
    temps = grp['temp_amb'].ffill().bfill().values
    times = grp['last_changed'].values
    deltaT = temps[-1] - temps[0]
    if deltaT < MIN_DELTA_T:
        continue
    mean_ext = grp['temp_ext'].mean()
    # interpolation précise entre points pour 16 et 19
    t16 = interp_time_for_target(times, temps, 16.0)
    t19 = interp_time_for_target(times, temps, 19.0)
    time_16_19_h = None
    if (t16 is not None) and (t19 is not None):
        time_16_19_h = (pd.to_datetime(t19) - pd.to_datetime(t16)).total_seconds() / 3600.0
        if time_16_19_h <= 0 or time_16_19_h > MAX_REASONABLE_TIME_H:
            time_16_19_h = None
    # fallback: if phase covers at least 3°C total, estimate by local average rate
    if time_16_19_h is None and deltaT >= DELTA_TARGET:
        rate = deltaT / duration_h
        if rate > 0:
            est = DELTA_TARGET / rate
            if est <= MAX_REASONABLE_TIME_H:
                time_16_19_h = est
    phases.append({
        'start': start, 'end': end, 'duration_h': duration_h, 'deltaT': deltaT,
        'mean_ext': mean_ext, 'time_16_19_h': time_16_19_h
    })

phases_df = pd.DataFrame(phases)
if phases_df.empty:
    print("Pas assez de phases de chauffe détectées.")
    sys.exit(0)

# bin par T_ext (plages entières)
min_ext = int(np.floor(phases_df['mean_ext'].min()))
max_ext = int(np.ceil(phases_df['mean_ext'].max()))
bins = np.arange(min_ext, max_ext+2, 1)
labels = [i for i in range(min_ext, max_ext+1)]
phases_df['T_ext_bin'] = pd.cut(phases_df['mean_ext'], bins=bins, right=False, labels=labels)

# agg : utiliser médiane du temps 16->19, ignorer NaN
grouped = phases_df.groupby('T_ext_bin').agg(
    count=('time_16_19_h','count'),
    n_valid_time=('time_16_19_h', lambda x: x.dropna().size),
    median_time=('time_16_19_h', lambda x: x.dropna().median() if x.dropna().size>0 else np.nan),
    mean_time=('time_16_19_h', lambda x: x.dropna().mean() if x.dropna().size>0 else np.nan)
).reset_index()

grouped = grouped[grouped['n_valid_time'] > 0]  # garder bins avec temps calculés
grouped.to_csv('phases_grouped_time16_19.csv', index=False)

# trace histogramme : x = T_min (bin), y = median_time
fig, ax = plt.subplots(figsize=(10,6))
x = grouped['T_ext_bin'].astype(int).astype(str).tolist()
y = grouped['median_time'].fillna(0).tolist()
ax.bar(x, y, color='C3', edgecolor='black')
ax.set_xlabel('Température extérieure (°C)')
ax.set_ylabel('Temps médian pour passer 16→19 (h)')
ax.set_title('Temps estimé 16→19 par plage T_ext (médiane)')
for i, val in enumerate(y):
    if not np.isnan(val) and val>0:
        ax.text(i, val+0.3, f'{val:.1f}h', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('time_16_19_by_ext_bin.png', dpi=200)
print("Saved time_16_19_by_ext_bin.png and phases_grouped_time16_19.csv")

# debug : afficher phases autour d'un bin (ex: 5°C) si besoin
check_bin = 5
print("\nPhases dans le bin {}°C (détails) :".format(check_bin))
print(phases_df[phases_df['T_ext_bin']==check_bin].to_string(index=False))