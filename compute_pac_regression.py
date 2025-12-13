# save as compute_pac_regression.py and run: python3 compute_pac_regression.py history.csv
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import sys
import matplotlib.pyplot as plt

fn = sys.argv[1] if len(sys.argv)>1 else 'history.csv'
df = pd.read_csv(fn, parse_dates=['last_changed'])
df = df.sort_values('last_changed').reset_index(drop=True)

# ensure numeric states
df['state_num'] = pd.to_numeric(df['state'], errors='coerce')

# entity ids - adapt names
e_salon = "sensor.maison_zone_1_temperature_ambiante"
e_ext = "sensor.maison_temperature_exterieure"
e_depart = "sensor.maison_zone_1_flow_temperature"
e_retour = "sensor.maison_zone_1_flow_return_temperature"

salon = df[df.entity_id==e_salon].copy()
ext = df[df.entity_id==e_ext].copy()
depart = df[df.entity_id==e_depart].copy()
retour = df[df.entity_id==e_retour].copy()

# merge on timestamp
merged = salon.merge(ext, on='last_changed', suffixes=('_salon','_ext'), how='outer')
merged = merged.merge(depart, on='last_changed', how='outer')
merged = merged.merge(retour, on='last_changed', how='outer', suffixes=('_depart','_retour'))
merged = merged.sort_values('last_changed').reset_index(drop=True)

# numeric states
merged['temp_salon'] = pd.to_numeric(merged['state_salon'], errors='coerce')
merged['temp_ext'] = pd.to_numeric(merged['state_ext'], errors='coerce')
merged['temp_depart'] = pd.to_numeric(merged['state_depart'], errors='coerce')
merged['temp_retour'] = pd.to_numeric(merged['state_retour'], errors='coerce')

# delta flow
merged['delta_flow'] = merged['temp_depart'] - merged['temp_retour']

# pac active threshold - heating when water temp increases
merged['pac_active'] = merged['temp_depart'].diff().fillna(0) > 0

# compute dt in hours and temperature derivative
merged['dt_h'] = merged['last_changed'].diff().dt.total_seconds().div(3600).fillna(0)
merged['dTdh'] = merged['temp_salon'].diff().div( merged['dt_h'].replace(0, np.nan) )

# group contiguous pac_active segments
merged['pac_flag'] = merged['pac_active'].astype(int)
merged['group'] = (merged['pac_flag'] != merged['pac_flag'].shift(1)).cumsum()

phases = []
for g, grp in merged.groupby('group'):
    start = grp['last_changed'].iloc[0]
    end = grp['last_changed'].iloc[-1]
    duration_h = (end - start).total_seconds() / 3600.0
    temps = grp['temp_salon'].ffill().bfill().values
    times = grp['last_changed'].values
    if len(temps) < 2:
        continue
    temp0 = temps[0]
    temp1 = temps[-1]
    deltaT = temp1 - temp0
    if pd.isna(deltaT):
        continue
    # Filtre : température de départ < 19°C
    if temp0 >= 19:
        continue
    # Filtre : augmentation de température d'eau d'au moins 1°C
    depart_start = grp['temp_depart'].iloc[0]
    depart_end = grp['temp_depart'].iloc[-1]
    if depart_end - depart_start < 1:
        continue
    rate = deltaT / duration_h if duration_h > 0 else np.nan
    mean_ext = grp['temp_ext'].mean()
    mean_depart = grp['temp_depart'].mean()
    mean_retour = grp['temp_retour'].mean()

    # calcul précis du temps pour passer de 16 -> 19 par interpolation si la phase couvre ces valeurs
    def interp_time_for_target(target):
        # cherche le premier passage où temp >= target
        for i in range(1, len(temps)):
            T_prev, T_cur = temps[i-1], temps[i]
            if (T_prev <= target <= T_cur) or (T_prev >= target >= T_cur):
                t_prev = pd.to_datetime(times[i-1])
                t_cur = pd.to_datetime(times[i])
                if T_cur == T_prev:
                    return t_cur  # pas de variation entre points
                frac = (target - T_prev) / (T_cur - T_prev)
                return t_prev + (t_cur - t_prev) * frac
        return None

    t16 = interp_time_for_target(16.0)
    t19 = interp_time_for_target(19.0)
    time_to_gain_3C_h = None
    if (t16 is not None) and (t19 is not None):
        time_to_gain_3C_h = (pd.to_datetime(t19) - pd.to_datetime(t16)).total_seconds() / 3600.0
        # filtrer cas aberrants (ex: négatif)
        if time_to_gain_3C_h <= 0 or time_to_gain_3C_h > 200:  # seuils ajustables
            time_to_gain_3C_h = None

    phases.append((start, end, duration_h, deltaT, rate, mean_ext, time_to_gain_3C_h, temp0, temp1, mean_depart, mean_retour))

phases_df = pd.DataFrame(phases, columns=[
    'start','end','duration_h','deltaT','rate','mean_ext','time_to_gain_3C','temp_start','temp_end','mean_depart','mean_retour'
])
# supprimer les phases sans mean_ext ou rate (nécessaires pour la régression)
phases_df = phases_df.dropna(subset=['mean_ext','rate']).reset_index(drop=True)

if len(phases_df)==0:
    print("No valid heating phases found. Consider lowering threshold or inspecting data.")
    sys.exit(1)

X = phases_df[['mean_ext', 'temp_start']].to_numpy()
y = phases_df['rate'].to_numpy()

# Modèle polynomial degré 2 pour plus de précision
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
reg = LinearRegression().fit(X_poly, y)
r2 = reg.score(X_poly, y)

# Coefficients
coefs = reg.coef_
intercept = reg.intercept_
feature_names = poly.get_feature_names_out(['T_ext', 'T_start'])
print(f"Polynomial model: rate = {intercept:.4f}")
for name, coef in zip(feature_names, coefs):
    if coef != 0:
        print(f" + {coef:.4f} * {name}")
print(f"R² = {r2:.3f}")

# Scatter des données réelles + droite de régression
plt.figure(figsize=(8,6))
plt.scatter(phases_df['mean_ext'], phases_df['rate'], alpha=0.7, color='C0', label='Données réelles')
# Pour la visualisation, on fixe temp_start à sa moyenne pour la ligne
temp_start_mean = phases_df['temp_start'].mean()
xs = np.linspace(phases_df['mean_ext'].min(), phases_df['mean_ext'].max(), 200).reshape(-1,1)
temp_starts = np.full(xs.shape, temp_start_mean)
X_pred = np.column_stack((xs.ravel(), temp_starts))
X_pred_poly = poly.transform(X_pred)
ys = reg.predict(X_pred_poly)
plt.plot(xs.ravel(), ys, color='C3', linewidth=2, label=f'Régression polynomiale (T_start={temp_start_mean:.1f})')

plt.xlabel('Température extérieure moyenne (°C)')
plt.ylabel('Vitesse de chauffage (°C/h)')
plt.title('Vitesse de chauffage vs Température extérieure — données et régression')
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('rate_vs_ext_regression.png', dpi=200)
print("Saved regression plot to rate_vs_ext_regression.png")

# Graphique 3D : rate en fonction de T_ext et T_start
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(phases_df['mean_ext'], phases_df['temp_start'], phases_df['rate'], color='C0', label='Données réelles')

# Surface de régression
x_grid = np.linspace(phases_df['mean_ext'].min(), phases_df['mean_ext'].max(), 20)
y_grid = np.linspace(phases_df['temp_start'].min(), phases_df['temp_start'].max(), 20)
X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
Z_grid = reg.predict(poly.transform(np.column_stack((X_grid.ravel(), Y_grid.ravel())))).reshape(X_grid.shape)

ax.plot_surface(X_grid, Y_grid, Z_grid, color='C3', alpha=0.5)
ax.set_xlabel('T_ext (°C)')
ax.set_ylabel('T_start (°C)')
ax.set_zlabel('Rate (°C/h)')
ax.set_title('Vitesse de chauffage en fonction de T_ext et T_start')
plt.savefig('rate_3d_surface.png', dpi=200)
print("Saved 3D surface plot to rate_3d_surface.png")

# Save outputs
phases_df.to_csv('phases_detected.csv', index=False)

# Regroupement par plage de température extérieure (bins entiers [n;n+1))
# si nécessaire, adapte la largeur des bins en modifiant step
min_ext = np.floor(phases_df['mean_ext'].min())
max_ext = np.ceil(phases_df['mean_ext'].max())
if max_ext == min_ext:
    bins = np.array([min_ext, max_ext + 1])
else:
    bins = np.arange(min_ext, max_ext + 1, 1)
labels = ["[{};{})".format(int(b), int(b+1)) for b in bins[:-1]]
phases_df['ext_bin'] = pd.cut(phases_df['mean_ext'], bins=bins, right=False, labels=labels)

# grouper en prenant la moyenne du time_to_gain_3C (ignorer les NaN)
grouped = phases_df.groupby('ext_bin', observed=False).agg(
    count=('rate','size'),
    mean_rate=('rate','mean'),
    mean_deltaT=('deltaT','mean'),
    mean_duration_h=('duration_h','mean'),
    mean_ext=('mean_ext','mean'),
    mean_time_16_19_h=('time_to_gain_3C','mean')
).reset_index()

grouped.to_csv('phases_grouped_by_ext_range.csv', index=False)
print("Saved grouped results to phases_grouped_by_ext_range.csv")

# Génération d'un histogramme / barplot des phases groupées par plage de température extérieure
x_labels = grouped['ext_bin'].astype(str).tolist()
counts = grouped['count'].fillna(0).astype(int).tolist()
mean_rates = grouped['mean_rate'].fillna(0).tolist()

fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)

# Histogramme du nombre de phases par bin
axes[0].bar(x_labels, counts, color='C0')
axes[0].set_title("Nombre de phases par plage de température extérieure")
axes[0].set_ylabel("Nombre de phases")
axes[0].tick_params(axis='x', rotation=45)

# Barplot de la vitesse moyenne (°C/h) par bin
axes[1].bar(x_labels, mean_rates, color='C1')
axes[1].set_title("Vitesse moyenne (°C/h) par plage de température extérieure")
axes[1].set_ylabel("Vitesse moyenne (°C/h)")
axes[1].set_xlabel("Plage T_ext")
axes[1].tick_params(axis='x', rotation=45)

plt.savefig('phases_grouped_hist.png')
print("Saved histogram to phases_grouped_hist.png")

# Histogramme du temps estimé pour passer de 16 à 19 °C par plage T_ext
deltaT_target = 3.0
grouped['time_to_gain_3C'] = deltaT_target / grouped['mean_rate'].replace(0, np.nan)

# Extraire T_min de chaque bin
grouped['T_min'] = grouped['ext_bin'].astype(str).str.extract(r'(\d+)').astype(int)

# Filtrer les bins avec au moins 1 phase et rate > seuil minimum
min_rate_threshold = 0.1  # °C/h — ajuste selon tes données
valid_for_time = grouped[(grouped['count'] > 0) & (grouped['mean_rate'] > min_rate_threshold)].copy()

# Extraire T_min de chaque bin
valid_for_time['T_min'] = valid_for_time['ext_bin'].astype(str).str.extract(r'(\d+)').astype(int)

# Calculer le temps
deltaT_target = 3.0
valid_for_time['time_to_gain_3C'] = deltaT_target / valid_for_time['mean_rate'].replace(0, np.nan)
valid_for_time['time_to_gain_3C_smooth'] = valid_for_time['time_to_gain_3C'].rolling(
    window=3, center=True, min_periods=1
).median()

fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

x_pos = range(len(valid_for_time))
times_smooth = valid_for_time['time_to_gain_3C_smooth'].fillna(0).tolist()
labels_min = valid_for_time['T_min'].astype(str).tolist()

ax.bar(x_pos, times_smooth, color='C2')
ax.set_xticks(x_pos)
ax.set_xticklabels(labels_min)
ax.set_title("Temps estimé pour passer de 16 à 19 °C (ΔT=3°C)")
ax.set_xlabel("T_ext min (°C)")
ax.set_ylabel("Temps (h)")
ax.grid(axis='y', alpha=0.3)

plt.savefig('time_to_gain_3C_hist.png')
print("Saved time-to-gain histogram to time_to_gain_3C_hist.png")

# affichage clair des résultats (avec les valeurs calculées)
print(f"Found {len(phases_df)} valid heating phases")
print("Modèle polynomial pour prédire la vitesse de chauffage.")
print(f"R² = {r2:.3f}")

# Calcul des corrélations
corr_cols = ['duration_h', 'deltaT', 'rate', 'mean_ext', 'temp_start', 'temp_end']
corr = phases_df[corr_cols].corr()
print("\nMatrice de corrélation :")
print(corr)
