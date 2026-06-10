import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ============================================================
# BACA DATA
# ============================================================
df = pd.read_excel(
    "Dataset_NTP_Sulteng_Merged.xlsx",
    sheet_name="Dataset"
)

print("=" * 60)
print("PREVIEW DATA (5 BARIS PERTAMA)")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("INFO KOLOM")
print("=" * 60)
print(df.dtypes)
print(f"\nTotal data: {len(df)} baris")

# ============================================================
# PARSING PERIODE -> TAHUN & BULAN
# ============================================================
df[["Tahun", "Bulan"]] = df["Periode"].str.split("-", expand=True)
df["Tahun"] = df["Tahun"].astype(int)

print("\n" + "=" * 60)
print("RENTANG DATA")
print("=" * 60)
print(f"Periode  : {df['Periode'].iloc[0]}  s/d  {df['Periode'].iloc[-1]}")
print(f"Tahun    : {df['Tahun'].min()} - {df['Tahun'].max()}")

# ============================================================
# STATISTIK DESKRIPTIF
# ============================================================
print("\n" + "=" * 60)
print("STATISTIK DESKRIPTIF")
print("=" * 60)
print(df[["NTP", "Harga_Gabah_GKP", "Harga_Beras", "IHK_Kota_Palu"]].describe().round(2))

# ============================================================
# MODEL REGRESI LINIER BERGANDA
# Variabel bebas (X) : Harga_Gabah_GKP, Harga_Beras, IHK_Kota_Palu
# Variabel terikat (Y): NTP
# ============================================================
X = df[["Harga_Gabah_GKP", "Harga_Beras", "IHK_Kota_Palu"]]
Y = df["NTP"]

model = LinearRegression()
model.fit(X, Y)

print("\n" + "=" * 60)
print("HASIL MODEL REGRESI LINIER BERGANDA")
print("Variabel Terikat : NTP (Nilai Tukar Petani)")
print("Variabel Bebas   : Harga Gabah GKP, Harga Beras, IHK Kota Palu")
print("=" * 60)
print(f"Intercept              = {model.intercept_:.6f}")
print(f"Koefisien Harga_Gabah  = {model.coef_[0]:.8f}")
print(f"Koefisien Harga_Beras  = {model.coef_[1]:.8f}")
print(f"Koefisien IHK_Kota_Palu= {model.coef_[2]:.8f}")

prediksi = model.predict(X)
r2 = r2_score(Y, prediksi)
print(f"\nR² (Koefisien Determinasi) = {r2:.4f}")
print(f"Artinya {r2*100:.2f}% variasi NTP dapat dijelaskan oleh model ini.")

# ============================================================
# PREDIKSI NTP BERDASARKAN DATA TERAKHIR PER TAHUN
# ============================================================
print("\n" + "=" * 60)
print("PREDIKSI NTP PER TAHUN (berdasarkan data bulan terakhir)")
print("=" * 60)
print(f"{'Tahun':<10} {'NTP Aktual':>15} {'NTP Prediksi':>15} {'Selisih':>10}")
print("-" * 55)

for tahun in sorted(df["Tahun"].unique()):
    data_tahun = df[df["Tahun"] == tahun]
    terakhir = data_tahun.sort_values("Periode").iloc[-1]

    X_pred = pd.DataFrame({
        "Harga_Gabah_GKP": [terakhir["Harga_Gabah_GKP"]],
        "Harga_Beras":     [terakhir["Harga_Beras"]],
        "IHK_Kota_Palu":   [terakhir["IHK_Kota_Palu"]]
    })

    hasil = model.predict(X_pred)[0]
    aktual = terakhir["NTP"]
    selisih = hasil - aktual

    print(
        f"{tahun:<10} "
        f"{aktual:>15.4f} "
        f"{hasil:>15.4f} "
        f"{selisih:>+10.4f}"
    )

# ============================================================
# PREDIKSI SKENARIO (contoh input manual)
# ============================================================
print("\n" + "=" * 60)
print("SIMULASI PREDIKSI NTP - SKENARIO HIPOTETIS")
print("=" * 60)

skenario = [
    {"label": "Harga Gabah Naik",   "Harga_Gabah_GKP": 6000, "Harga_Beras": 13000, "IHK_Kota_Palu": 145},
    {"label": "Harga Beras Tinggi", "Harga_Gabah_GKP": 5500, "Harga_Beras": 15000, "IHK_Kota_Palu": 150},
    {"label": "Kondisi Normal",     "Harga_Gabah_GKP": 5000, "Harga_Beras": 12000, "IHK_Kota_Palu": 143},
]

for s in skenario:
    X_s = pd.DataFrame({
        "Harga_Gabah_GKP": [s["Harga_Gabah_GKP"]],
        "Harga_Beras":     [s["Harga_Beras"]],
        "IHK_Kota_Palu":   [s["IHK_Kota_Palu"]]
    })
    hasil = model.predict(X_s)[0]
    print(
        f"Skenario '{s['label']:<20}' "
        f"-> NTP Prediksi: {hasil:.4f}"
    )

print("\n" + "=" * 60)
print("Selesai.")
print("=" * 60)
