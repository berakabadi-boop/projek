# utils/parser.py
import pandas as pd
import numpy as np
import re
from typing import Tuple, Optional


def extract_quantity_from_text(text: str) -> Tuple[str, int]:
    
    if pd.isna(text):
        return "", 1

    text = str(text).strip()

    # Pattern untuk menangkap angka diikuti 'x' atau ' x'
    patterns = [
        r'(\d+)\s*x\s*$',  # angka di akhir dengan x
        r'(\d+)\s*X\s*$',  # angka di akhir dengan X (uppercase)
        r'\s+(\d+)\s*x\s*$',  # spasi + angka + x
        r'\s+(\d+)\s*X\s*$',  # spasi + angka + X
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            quantity = int(match.group(1))
            # Hapus bagian quantity dari nama barang
            clean_name = re.sub(pattern, '', text, flags=re.IGNORECASE).strip()
            return clean_name, quantity

    # Jika tidak ada pattern yang cocok, return original dan quantity 1
    return text, 1


def normalize_product_name(name: str) -> str:
    """
    Normalize product name for matching with price list
    """
    if pd.isna(name):
        return ""

    name = str(name).strip().lower()
    # Hapus spasi ganda
    name = re.sub(r'\s+', ' ', name)
    return name


def find_product_price(product_name: str, df_harga: pd.DataFrame,
                       price_col: str = 'harga_satuan',
                       name_col: str = 'nama_barang') -> Optional[float]:
    """
    Find product price from price list
    """
    if product_name == "":
        return None

    normalized_search = normalize_product_name(product_name)

    # Normalisasi kolom nama di df_harga
    df_harga_normalized = df_harga.copy()
    df_harga_normalized['nama_normalized'] = df_harga_normalized[name_col].apply(normalize_product_name)

    # Cari exact match dulu
    exact_match = df_harga_normalized[df_harga_normalized['nama_normalized'] == normalized_search]
    if not exact_match.empty:
        return float(exact_match.iloc[0][price_col])

    # Cari partial match (nama produk mengandung search term atau sebaliknya)
    for idx, row in df_harga_normalized.iterrows():
        price_name = row['nama_normalized']
        if normalized_search in price_name or price_name in normalized_search:
            return float(row[price_col])

    return None


def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add advanced features for better anomaly detection
    """
    df_enhanced = df.copy()

    # 1. Rasio features
    df_enhanced['rasio_total_barang'] = df_enhanced['total_transaksi'] / (df_enhanced['total_barang'] + 1)
    df_enhanced['rasio_harga_satuan'] = df_enhanced['total_transaksi'] / (
                df_enhanced['jumlah'] * df_enhanced['harga_satuan'] + 1)

    # 2. Log transformation untuk skewed features
    df_enhanced['log_total_transaksi'] = np.log1p(df_enhanced['total_transaksi'])
    df_enhanced['log_total_barang'] = np.log1p(df_enhanced['total_barang'])

    # 3. Deviation from expected
    df_enhanced['deviation_amount'] = np.abs(df_enhanced['selisih_harga'])
    df_enhanced['deviation_pct'] = np.abs(df_enhanced['persentase_selisih'])

    # 4. Price per unit consistency
    expected_unit_price = df_enhanced['total_transaksi'] / (df_enhanced['jumlah'] + 0.001)
    df_enhanced['unit_price_diff'] = np.abs(expected_unit_price - df_enhanced['harga_satuan'])

    # 5. Categorical encoding untuk time features
    if 'jam_transaksi' in df_enhanced.columns:
        # Time of day categories: pagi, siang, sore, malam
        df_enhanced['waktu_kategori'] = pd.cut(
            df_enhanced['jam_transaksi'],
            bins=[-1, 6, 12, 18, 24],
            labels=[0, 1, 2, 3]
        ).astype(int)

    if 'hari' in df_enhanced.columns:
        # Weekend flag
        df_enhanced['is_weekend'] = df_enhanced['hari'].isin(['Saturday', 'Sunday']).astype(int)

    # 6. Z-score for numerical features
    for col in ['total_transaksi', 'total_barang', 'harga_satuan']:
        if col in df_enhanced.columns:
            mean_val = df_enhanced[col].mean()
            std_val = df_enhanced[col].std()
            if std_val > 0:
                df_enhanced[f'{col}_zscore'] = (df_enhanced[col] - mean_val) / std_val
            else:
                df_enhanced[f'{col}_zscore'] = 0

    return df_enhanced


def proses_transaksi_dengan_harga(df_transaksi: pd.DataFrame,
                                  df_harga: pd.DataFrame) -> pd.DataFrame:
    

    # Identifikasi kolom yang ada
    possible_date_cols = ['tgl', 'tanggal', 'date', 'waktu']
    possible_product_cols = ['nama_barang', 'barang', 'produk', 'product', 'nama']
    possible_total_cols = ['total_transaksi', 'total', 'harga', 'price']

    # Cari kolom yang sesuai
    date_col = None
    for col in possible_date_cols:
        if col in df_transaksi.columns:
            date_col = col
            break

    product_col = None
    for col in possible_product_cols:
        if col in df_transaksi.columns:
            product_col = col
            break

    total_col = None
    for col in possible_total_cols:
        if col in df_transaksi.columns:
            total_col = col
            break

    if not product_col:
        raise ValueError("Kolom nama barang tidak ditemukan. Gunakan nama: nama_barang, barang, produk, atau nama")

    if not total_col:
        raise ValueError("Kolom total tidak ditemukan. Gunakan nama: total_transaksi, total, atau harga")

    # Identifikasi kolom di df_harga
    harga_product_col = None
    for col in possible_product_cols:
        if col in df_harga.columns:
            harga_product_col = col
            break

    if not harga_product_col:
        raise ValueError(
            "Kolom nama barang tidak ditemukan di file harga. Gunakan nama: nama_barang, barang, produk, atau nama")

    if 'harga_satuan' not in df_harga.columns and 'harga' not in df_harga.columns:
        raise ValueError("Kolom harga_satuan tidak ditemukan di file harga")

    harga_price_col = 'harga_satuan' if 'harga_satuan' in df_harga.columns else 'harga'

    # Proses data
    df_result = df_transaksi.copy()

    # Extract quantity dari nama barang
    extraction_results = df_result[product_col].apply(extract_quantity_from_text)
    df_result['nama_barang_bersih'] = extraction_results.apply(lambda x: x[0])
    df_result['jumlah'] = extraction_results.apply(lambda x: x[1])

    # Cari harga satuan dari daftar harga
    df_result['harga_satuan'] = df_result['nama_barang_bersih'].apply(
        lambda x: find_product_price(x, df_harga, harga_price_col, harga_product_col)
    )

    # Tandai produk yang tidak ditemukan harganya
    df_result['harga_ditemukan'] = df_result['harga_satuan'].notna()

    # Set default harga untuk yang tidak ditemukan (gunakan harga dari total / jumlah)
    mask_not_found = df_result['harga_satuan'].isna()
    df_result.loc[mask_not_found, 'harga_satuan'] = (
            df_result.loc[mask_not_found, total_col] / df_result.loc[mask_not_found, 'jumlah']
    )

    # Hitung total_barang (seharusnya) = jumlah * harga_satuan
    df_result['total_barang'] = df_result['jumlah'] * df_result['harga_satuan']

    # Rename kolom total
    if total_col != 'total_transaksi':
        df_result['total_transaksi'] = df_result[total_col]

    # Hitung selisih/diskon
    # Positif = ada diskon, Negatif = overcharge
    df_result['selisih_harga'] = df_result['total_barang'] - df_result['total_transaksi']
    df_result['persentase_selisih'] = (df_result['selisih_harga'] / (df_result['total_barang'] + 0.001) * 100).round(2)

    # Flag mencurigakan jika:
    # 1. Harga tidak ditemukan di daftar
    # 2. Selisih lebih dari 20%
    # 3. Harga satuan negatif atau 0
    df_result['flag_mencurigakan'] = (
            (~df_result['harga_ditemukan']) |
            (np.abs(df_result['persentase_selisih']) > 20) |
            (df_result['harga_satuan'] <= 0) |
            (df_result['total_transaksi'] <= 0)
    )

    # Proses tanggal jika ada
    if date_col:
        try:
            df_result['tanggal'] = pd.to_datetime(df_result[date_col], errors='coerce')
            df_result['tanggal_ordinal'] = df_result['tanggal'].apply(
                lambda x: x.toordinal() if pd.notnull(x) else 0
            )
            # Extract fitur waktu
            df_result['hari'] = df_result['tanggal'].dt.day_name()
            df_result['jam_transaksi'] = df_result['tanggal'].dt.hour
            df_result['bulan'] = df_result['tanggal'].dt.month
        except Exception:
            pass

    # Pilih kolom yang penting untuk ML
    output_columns = ['jumlah', 'harga_satuan', 'total_barang', 'total_transaksi',
                      'selisih_harga', 'persentase_selisih', 'flag_mencurigakan',
                      'nama_barang_bersih', 'harga_ditemukan']

    # Tambahkan kolom tanggal jika ada
    if 'tanggal' in df_result.columns:
        output_columns.extend(['tanggal', 'tanggal_ordinal'])
        if 'hari' in df_result.columns:
            output_columns.append('hari')
        if 'jam_transaksi' in df_result.columns:
            output_columns.append('jam_transaksi')
        if 'bulan' in df_result.columns:
            output_columns.append('bulan')

    # Tambahkan kolom tambahan yang mungkin berguna
    for col in df_result.columns:
        if col not in output_columns and col not in [product_col, total_col, date_col]:
            output_columns.append(col)

    # Filter kolom yang ada
    output_columns = [col for col in output_columns if col in df_result.columns]

    return df_result[output_columns]